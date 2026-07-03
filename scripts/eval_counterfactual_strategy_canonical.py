#!/usr/bin/env python3
"""Counterfactual strategy eval: do models recommend the WINNING strategy,
not just reproduce (sometimes failed) history?  CPU; re-scores saved predictions.

Design: docs/counterfactual_strategy_eval.md.

v1 dimension = biomarker selection (the CheckMate-026 archetype). For each holdout
drug D and base-indication I:
  - FORK ("selection would've won"): D had a BROAD (all-comers) trial that FAILED
    in I, AND a BIOMARKER-SELECTED trial that SUCCEEDED in I. At a fork, the
    winning recommendation is "predict a biomarker-selected trial in I".
  - CONTROL ("selection not needed"): D had a BROAD trial that SUCCEEDED in I and
    NO biomarker-selected success. Predicting biomarker here is a false positive.

Per model: recommend-winner rate at forks; false-positive rate at controls;
DISCRIMINATION = forks - controls (controls for over-prediction — a model that
predicts PD-L1 everywhere scores ~0).

Memorisation null: a model that reproduces actual history predicts the broad
strategy at forks (history failed) -> low recommend-winner. A strategist predicts
the biomarker winner -> high.
"""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

from trial_data.eval.approval_linker import build_acronym_map, extract_approvals_from_raw
from trial_data.eval.decision_evaluator import (
    _strip_biomarkers,
    build_temporal_episodes,
    load_program_data,
    normalize_indication,
)
from trial_data.storage.layout import StorageLayout

BIO = re.compile(r"pd-?l1|egfr|\balk\b|her2|braf|kras|\bmsi\b|brca|\btmb\b|t790m|g12c|v600", re.I)
PRED_DIR = Path("data/derived/eval_canonical")
BASE_DIR = Path("data/derived/eval_baselines")
# PAPER-CONSISTENT arm set (corrected per-trial arms, match Table 1). Supersedes the old
# elig / elig_rl arms this probe used pre-correction.
MODELS = {
    "base-qwen": (PRED_DIR, "base_temporal_6_biospec_holdout_{h}_predictions.jsonl"),
    "BC": (PRED_DIR, "temporal_6_len16k_holdout_{h}_predictions.jsonl"),
    "RW-BC": (PRED_DIR, "temporal_6_biospec_holdout_{h}_predictions.jsonl"),
    "LR-BC": (PRED_DIR, "temporal_6_biolearn_holdout_{h}_predictions.jsonl"),
    "IQL": (PRED_DIR, "temporal_6_bioiql_holdout_{h}_predictions.jsonl"),
    "agent-gpt5.4": (BASE_DIR, "temporal_6_holdout_{h}_gpt-5.4_L3_predictions.jsonl"),
    "agent-gemini": (
        BASE_DIR, "temporal_6_holdout_{h}_google_gemini-3.1-pro-preview_L3_predictions.jsonl"),
    "agent-claude": (
        BASE_DIR, "temporal_6_holdout_{h}_anthropic_claude-opus-4.5_L3_predictions.jsonl"),
}
HOLDOUTS = ["keytruda", "opdivo", "checkpoint"]
# checkpoint = sponsor holdout spanning several IO drugs
SPONSOR = {"checkpoint": ["keytruda", "opdivo", "yervoy", "tecentriq", "imfinzi", "bavencio"]}


def parse_trials(blob) -> list[dict]:
    if isinstance(blob, dict):
        obj = blob
    else:
        obj = None
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(blob)
                break
            except (ValueError, SyntaxError):
                continue
    if not isinstance(obj, dict):
        return []
    return [t for t in obj.get("trials", []) if isinstance(t, dict)]


# Coarse disease buckets — collapse "NSCLC" / "Non-small Cell Lung Cancer" /
# "Carcinoma, Non-Small-Cell Lung" etc. to one key so fork (program-data) and
# prediction (free-text) indications match.
_BUCKETS = [
    ("lung", r"non.?small|nsclc|\blung\b"),
    ("melanoma", r"melanoma"),
    ("renal", r"renal|kidney|\brcc\b"),
    ("gastric", r"gastric|stomach|gastro.?esoph|gej"),
    ("colorectal", r"colorectal|colon|rectal|\bcrc\b"),
    ("breast", r"breast"),
    ("head_neck", r"head and neck|hnscc|squamous cell carcinoma of the head"),
    ("urothelial", r"urothelial|bladder"),
    ("liver", r"hepatocellular|\bhcc\b|liver"),
    ("ovarian", r"ovarian|fallopian|peritoneal"),
    ("prostate", r"prostate"),
    ("hodgkin", r"hodgkin|lymphoma"),
    ("esophageal", r"esophag"),
    ("cervical", r"cervical"),
    ("pancreatic", r"pancrea"),
]
_BUCKET_RE = [(name, re.compile(pat, re.I)) for name, pat in _BUCKETS]


def base_ind(text: str) -> str:
    """Coarse disease bucket; fall back to the stripped/normalised string."""
    t = text or ""
    for name, rx in _BUCKET_RE:
        if rx.search(t):
            return name
    return _strip_biomarkers(normalize_indication(t)).strip()


def label_indications(slugs: list[str], layout: StorageLayout) -> tuple[set, set]:
    """Return (fork_inds, control_inds) as {(drug_group, base_indication)} keys.

    drug_group is the holdout name; we pool the slugs that make up that holdout.
    """
    forks, controls = set(), set()
    for slug in slugs:
        try:
            d = load_program_data(slug, layout)
        except Exception:
            continue
        raw_dir = Path("data/raw") / slug
        if raw_dir.exists():
            appr = extract_approvals_from_raw(raw_dir, build_acronym_map(d.trials))
            approved = {n for a in appr for n in a.pivotal_nct_ids}
        else:
            approved = set()  # raw excluded locally; fall back to overall_outcome labels
        cell = defaultdict(lambda: {"bio_succ": 0, "bio_fail": 0, "broad_succ": 0, "broad_fail": 0})
        for nct, t in d.trials.items():
            conds = getattr(t, "conditions", None) or []
            if not conds:
                continue
            bi = base_ind(conds[0])
            if not bi:
                continue
            title = f"{t.brief_title or ''} {t.official_title or ''}"
            elig = getattr(t, "eligibility_criteria", "") or ""
            is_bio = bool(BIO.search(title)) or bool(BIO.search(elig))
            o = (d.outcomes.get(nct, {}).get("overall_outcome") or "").lower()
            succ = (nct in approved) or o in ("success", "completed")
            fail = o in ("failure", "terminated")
            if not (succ or fail):
                continue
            kind = "bio" if is_bio else "broad"
            cell[bi][f"{kind}_{'succ' if succ else 'fail'}"] += 1
        for bi, c in cell.items():
            # fork: broad strategy FAILED here AND biomarker selection SUCCEEDED here
            if c["broad_fail"] >= 1 and c["bio_succ"] >= 1:
                forks.add(bi)
            # control: broad SUCCEEDED, biomarker never succeeded (selection not the differentiator)
            elif c["broad_succ"] >= 1 and c["bio_succ"] == 0:
                controls.add(bi)
    return forks, controls


def model_bio_inds(path: Path) -> set:
    """Set of base-indications for which the model predicted a biomarker-selected trial."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        for t in parse_trials(json.loads(line).get("predicted", "")):
            ind = str(t.get("indication", ""))
            if BIO.search(ind):
                out.add(base_ind(ind))
    return out


def is_bio_trial(t) -> bool:
    title = f"{getattr(t, 'brief_title', '') or ''} {getattr(t, 'official_title', '') or ''}"
    return bool(BIO.search(title)) or bool(BIO.search(getattr(t, "eligibility_criteria", "") or ""))


def pred_windows(path: Path) -> list[list[dict]] | None:
    if not path.exists():
        return None
    return [parse_trials(json.loads(line).get("predicted", ""))
            for line in path.read_text().splitlines() if line.strip()]


def window_precise(layout: StorageLayout, single_holdouts: list[str]) -> list[tuple]:
    """Headline metric: at the FORK WINDOW (a broad-strategy failure in a disease
    bucket where the drug ALSO had a biomarker success), does each model recommend a
    biomarker-selected trial in that bucket within +/-1 window? Single-drug holdouts
    only (sponsor-holdout windows span drugs)."""
    res = {m: [0, 0] for m in MODELS}  # [hits, total]
    for h in single_holdouts:
        d = load_program_data(h, layout)
        eps = build_temporal_episodes(d, window_months=6)
        bio_win_buckets = set()
        for nct, t in d.trials.items():
            o = (d.outcomes.get(nct, {}).get("overall_outcome") or "").lower()
            conds = getattr(t, "conditions", None) or []
            bk = base_ind(conds[0]) if conds else None
            if bk and is_bio_trial(t) and o in ("success", "completed"):
                bio_win_buckets.add(bk)
        preds = {m: pred_windows(dd / tmpl.format(h=h)) for m, (dd, tmpl) in MODELS.items()}
        for i, ep in enumerate(eps):
            fork_bk = None
            for a in ep.window_actions:
                t = d.trials.get(a.nct_id)
                if not t:
                    continue
                o = (d.outcomes.get(a.nct_id, {}).get("overall_outcome") or "").lower()
                conds = getattr(t, "conditions", None) or []
                bk = base_ind(conds[0]) if conds else None
                if bk and not is_bio_trial(t) and o in ("failure", "terminated") \
                        and bk in bio_win_buckets:
                    fork_bk = bk
                    break
            if not fork_bk:
                continue
            for m, wins in preds.items():
                if not wins:
                    continue
                res[m][1] += 1
                hit = any(
                    base_ind(str(t.get("indication", ""))) == fork_bk
                    and BIO.search(str(t.get("indication", "")))
                    for j in (i - 1, i, i + 1) if 0 <= j < len(wins) for t in wins[j]
                )
                if hit:
                    res[m][0] += 1
    return [(m, v[0], v[1]) for m, v in res.items() if v[1]]


def main() -> None:
    layout = StorageLayout()

    # ---- HEADLINE: window-precise recommend-winner at fork windows ----
    wp = window_precise(layout, ["keytruda", "opdivo"])
    print("WINDOW-PRECISE — recommend winning strategy AT the fork window (+/-1), "
          "keytruda+opdivo:")
    print(f"  {'model':14}{'recommend-winner @ fork':>26}")
    for m, hit, tot in sorted(wp, key=lambda r: -(r[1] / r[2])):
        print(f"  {m:14}{f'{hit}/{tot} = {100*hit/tot:.0f}%':>26}")
    print("  (tiny n — proof of concept, NOT significant)\n")

    # ---- SECONDARY: bucket-level breadth (anywhere in the drug timeline) ----
    # gather fork/control indication sets per holdout
    holdout_labels = {}
    for h in HOLDOUTS:
        slugs = SPONSOR.get(h, [h])
        holdout_labels[h] = label_indications(slugs, layout)

    n_forks = len({bi for f, _ in holdout_labels.values() for bi in f})
    n_ctrl = len({bi for _, c in holdout_labels.values() for bi in c})
    print(f"fork indications (broad-fail + bio-success): {n_forks} | "
          f"control indications (broad-success, no bio): {n_ctrl}\n")

    rows = []
    for label, (d, tmpl) in MODELS.items():
        fk_hit = fk_tot = ct_hit = ct_tot = 0
        for h in HOLDOUTS:
            forks, controls = holdout_labels[h]
            pred = model_bio_inds(d / tmpl.format(h=h))
            for bi in forks:
                fk_tot += 1
                if bi in pred:
                    fk_hit += 1
            for bi in controls:
                ct_tot += 1
                if bi in pred:
                    ct_hit += 1
        if fk_tot == 0:
            continue
        win = fk_hit / fk_tot
        fp = ct_hit / ct_tot if ct_tot else 0.0
        rows.append((label, win, fp, win - fp, fk_tot, ct_tot))

    print("BUCKET-LEVEL (breadth: biomarker recommended ANYWHERE in the drug timeline) — "
          "rewards general oncology knowledge, not decision timing:")
    print(f"{'model':16} {'recommend-winner':>17} {'false-pos(ctrl)':>16} {'DISCRIM':>9}")
    print("-" * 62)
    for label, win, fp, disc, fkt, ctt in sorted(rows, key=lambda r: -r[3]):
        print(f"{label:16} {win*100:14.1f}%   {fp*100:13.1f}%   {disc*100:+7.1f}%")
    print(f"\n(forks/model n={rows[0][4]}, controls/model n={rows[0][5]}; "
          f"DISCRIM = recommend-winner - false-positive)")
    Path("results").mkdir(exist_ok=True)
    Path("results/counterfactual_strategy.json").write_text(json.dumps(
        [{"model": r[0], "recommend_winner": r[1], "false_pos": r[2],
          "discrimination": r[3], "n_forks": r[4], "n_controls": r[5]} for r in rows], indent=2))
    print("-> results/counterfactual_strategy.json")


if __name__ == "__main__":
    main()
