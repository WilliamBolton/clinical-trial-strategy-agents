#!/usr/bin/env python3
"""Timing-specific 'avoid the failed trial' eval (CPU, re-scores saved predictions).

Unit = a CONTEMPORANEOUS, SUBSTANTIVE pair (F, S) for the same drug + disease:
F failed, S succeeded, started within 24 months of each other (a real fork), both
Phase 2/3 or large-n (not tiny terminated stubs). They differ on >=1 design DIMENSION:
  biomarker (selection vs all-comers) | line (1L vs 2L+) | combo (vs mono) |
  endpoint (primary_endpoint_type) | enrollment (size bucket).

At F's DECISION WINDOW (the 6-month window F was initiated in, +/-1), for each model we
ask, among its predicted trials in F's disease:
  - REPEAT  : did it predict F's losing design value on the differing dimension?
  - AVOID/WINNER: did it predict S's winning design value instead?
A good decision agent repeats less and chooses the winner more. An imitator reproduces F.

Both F and S are featurised with the SAME schema builder used for predictions
(build_trial_schema_dict), so values are directly comparable.

Single-drug holdouts only (clean window alignment). CPU; no model re-run.
"""

from __future__ import annotations

import ast
import json
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path

from trial_data.eval.decision_evaluator import (
    _strip_biomarkers,
    build_temporal_episodes,
    build_trial_schema_dict,
    load_program_data,
    normalize_indication,
)
from trial_data.storage.layout import StorageLayout

BIO = re.compile(r"pd-?l1|egfr|\balk\b|her2|braf|kras|\bmsi\b|brca|\btmb\b|t790m|g12c|v600", re.I)
L1 = re.compile(r"first.?line|\b1l\b|untreated|newly diagnosed|frontline", re.I)
L2 = re.compile(r"second.?line|\b2l\b|previously treated|refractory|relapsed|pretreated", re.I)
PRED_DIR = Path("data/derived/eval_canonical")
BASE_DIR = Path("data/derived/eval_baselines")
# PAPER-CONSISTENT arm set: the corrected PER-TRIAL reward arms, matching Table 1 exactly.
# RW-BC = biospec (per-trial specified reward, Eq. 1 — CheckMate gets the MINIMUM, not the old
# window-pooled weight-3.0). LR-BC = biolearn (per-trial learned). IQL = bioiql (single
# value-based). These SUPERSEDE the old rl/irl/iql_g095 arms the probe used pre-correction.
MODELS = {
    "base-qwen": (PRED_DIR, "base_temporal_6_biospec_holdout_{h}_predictions.jsonl"),
    "BC": (PRED_DIR, "temporal_6_len16k_holdout_{h}_predictions.jsonl"),
    "RW-BC": (PRED_DIR, "temporal_6_biospec_holdout_{h}_predictions.jsonl"),
    "LR-BC": (PRED_DIR, "temporal_6_biolearn_holdout_{h}_predictions.jsonl"),
    "IQL": (PRED_DIR, "temporal_6_bioiql_holdout_{h}_predictions.jsonl"),
    "agent-gpt5.4": (BASE_DIR, "temporal_6_holdout_{h}_gpt-5.4_L3_predictions.jsonl"),
    "agent-claude": (
        BASE_DIR, "temporal_6_holdout_{h}_anthropic_claude-opus-4.5_L3_predictions.jsonl"),
    "agent-gemini": (
        BASE_DIR, "temporal_6_holdout_{h}_google_gemini-3.1-pro-preview_L3_predictions.jsonl"),
    "agent-qwen3-235b": (
        BASE_DIR, "temporal_6_holdout_{h}_qwen_qwen3-235b-a22b-thinking-2507_L3_predictions.jsonl"),
}
HOLDOUTS = (os.environ.get("AF_HOLDOUTS") or
            "keytruda opdivo tagrisso imbruvica gleevec").split()

_BUCKETS = [
    ("lung", r"non.?small|nsclc|\blung\b"), ("melanoma", r"melanoma"),
    ("renal", r"renal|kidney|\brcc\b"), ("gastric", r"gastric|stomach|gastro.?esoph|gej"),
    ("colorectal", r"colorectal|colon|rectal|\bcrc\b"), ("breast", r"breast"),
    ("head_neck", r"head and neck|hnscc"), ("urothelial", r"urothelial|bladder"),
    ("liver", r"hepatocellular|\bhcc\b|liver"), ("ovarian", r"ovarian"),
]
_BR = [(n, re.compile(p, re.I)) for n, p in _BUCKETS]


def bucket(text: str) -> str | None:
    for n, rx in _BR:
        if rx.search(text or ""):
            return n
    return None


def mech_class(moa: str | None) -> str:
    """Coarse mechanism class so cross-drug, same-mechanism forks match
    (e.g. pembrolizumab + nivolumab -> PD(L)1; KEYNOTE-024 vs CheckMate-026)."""
    m = (moa or "").lower()
    if "pd-1" in m or "pd-l1" in m:
        return "PD(L)1"
    if "ctla" in m:
        return "CTLA4"
    if "egfr" in m:
        return "EGFR-TKI"
    if "btk" in m:
        return "BTK"
    if "parp" in m:
        return "PARP"
    if re.search(r"\balk\b", m):
        return "ALK"
    if "her2" in m or "trastuzumab" in m:
        return "HER2"
    if "cdk" in m:
        return "CDK4/6"
    return m or "other"


def dims(feat: dict) -> dict:
    """Extract comparable dimension values from a schema dict."""
    ind = str(feat.get("indication") or "")
    line = "1L" if L1.search(ind) else ("2L+" if L2.search(ind) else None)
    return {
        "biomarker": bool(BIO.search(ind)),
        "line": line,
        "combo": bool(feat.get("combo_partners")),
        "endpoint": feat.get("primary_endpoint_type"),
        "enrollment": feat.get("enrollment_bucket"),
    }


def substantive(t) -> bool:
    ph = " ".join(getattr(t, "phases", None) or [])
    n = (getattr(t, "enrollment", None).count if getattr(t, "enrollment", None) else 0) or 0
    return ("Phase 3" in ph) or ("Phase 2" in ph and n >= 100) or n >= 200


def parse_pred(blob) -> list[dict]:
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
    return obj.get("trials", []) if isinstance(obj, dict) else []


def pred_windows(path: Path) -> list[list[dict]] | None:
    if not path.exists():
        return None
    return [parse_pred(json.loads(line).get("predicted", ""))
            for line in path.read_text().splitlines() if line.strip()]


def bootstrap_ci(samples: list[int], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI on the mean of per-instance net values (in {-1,0,1})."""
    import random
    if not samples:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(samples)
    means = []
    for _ in range(n):
        means.append(sum(samples[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    return (means[int(0.025 * n)] * 100, means[int(0.975 * n)] * 100)


def build_success_pool(layout: StorageLayout) -> list[dict]:
    """All substantive succeeded trials across ALL drugs, tagged with mechanism
    class + disease bucket + start date + schema dims + drug, for cross-drug matching."""
    pool = []
    for slug in sorted(d for d in os.listdir("assets") if os.path.isdir(f"assets/{d}")):
        try:
            d = load_program_data(slug, layout)
        except Exception:
            continue
        mech = mech_class(getattr(d.asset, "mechanism_of_action", None))
        for nct, t in d.trials.items():
            o = (d.outcomes.get(nct, {}).get("overall_outcome") or "").lower()
            sd = getattr(t, "start_date", None)
            conds = getattr(t, "conditions", None) or []
            if o not in ("success", "completed") or not conds or not isinstance(sd, date) \
                    or not substantive(t):
                continue
            bk = bucket(_strip_biomarkers(normalize_indication(conds[0])))
            if not bk:
                continue
            pool.append({"mech": mech, "bk": bk, "sd": sd, "drug": slug,
                         "dims": dims(build_trial_schema_dict(t, d.asset, slug))})
    return pool


def main() -> None:
    layout = StorageLayout()
    acc = {m: {} for m in MODELS}
    samples = {m: [] for m in MODELS}          # binary net (win - repeat) per instance
    samples_share = {m: [] for m in MODELS}    # coverage-normalised net SHARE per instance
    coverage = {m: [0, 0] for m in MODELS}     # [total predicted trials, total windows]
    # per-FORK (per failed trial): avoidance% + winner-hit%
    fork_acc = {m: {"forks": 0, "engaged": 0, "avoid_uncond": 0, "avoid_eng": 0, "won": 0}
                for m in MODELS}

    s_pool = build_success_pool(layout)  # cross-drug, same-mechanism comparators
    n_cross = n_same = n_forks = 0

    for h in HOLDOUTS:
        d = load_program_data(h, layout)
        mech_h = mech_class(getattr(d.asset, "mechanism_of_action", None))
        eps = build_temporal_episodes(d, window_months=6)

        def win_idx(sd):
            for i, ep in enumerate(eps):
                if ep.window_start and ep.window_end and ep.window_start <= sd <= ep.window_end:
                    return i
            return None

        preds = {m: pred_windows(dd / tmpl.format(h=h)) for m, (dd, tmpl) in MODELS.items()}
        for m, wins in preds.items():
            if wins:
                coverage[m][0] += sum(len(w) for w in wins)
                coverage[m][1] += len(wins)

        for nct, t in d.trials.items():
            o = (d.outcomes.get(nct, {}).get("overall_outcome") or "").lower()
            sd = getattr(t, "start_date", None)
            conds = getattr(t, "conditions", None) or []
            if o not in ("failure", "terminated") or not conds or not isinstance(sd, date) \
                    or not substantive(t):
                continue
            bk = bucket(_strip_biomarkers(normalize_indication(conds[0])))
            if not bk:
                continue
            wi = win_idx(sd)
            if wi is None:
                continue
            fdims = dims(build_trial_schema_dict(t, d.asset, h))
            # matched winners: same MECHANISM CLASS + disease, contemporaneous, not F itself
            matched = [s for s in s_pool if s["mech"] == mech_h and s["bk"] == bk
                       and abs((sd - s["sd"]).days) <= 730
                       and not (s["drug"] == h and s["sd"] == sd)]
            if not matched:
                continue
            # per-fork, per-model flags: engaged (predicted anything in F's bucket here),
            # reproduced F's design (any differing dim), hit the winner (any differing dim)
            engaged, f_rep, f_win = {}, {}, {}
            for m, wins in preds.items():
                if not wins:
                    continue
                engaged[m] = any(
                    bucket(str(pt.get("indication") or "")) == bk
                    for j in (wi - 1, wi, wi + 1) if 0 <= j < len(wins) for pt in wins[j])
                f_rep[m] = False
                f_win[m] = False
            scored_any = False
            for dim, fval in fdims.items():
                if fval is None:
                    continue
                svals = [s["dims"][dim] for s in matched
                         if s["dims"][dim] is not None and s["dims"][dim] != fval]
                if not svals:
                    continue
                winner = Counter(svals).most_common(1)[0][0]
                scored_any = True
                for m, wins in preds.items():
                    if not wins:
                        continue
                    pdims = [dims(pt)[dim] for j in (wi - 1, wi, wi + 1) if 0 <= j < len(wins)
                             for pt in wins[j] if bucket(str(pt.get("indication") or "")) == bk]
                    if not pdims:
                        continue
                    a = acc[m].setdefault(dim, {"rep": 0, "win": 0, "tot": 0,
                                                "ws": 0.0, "rs": 0.0})
                    a["tot"] += 1
                    rep_hit = int(fval in pdims)
                    win_hit = int(winner in pdims)
                    a["rep"] += rep_hit
                    a["win"] += win_hit
                    if rep_hit:
                        f_rep[m] = True
                    if win_hit:
                        f_win[m] = True
                    samples[m].append(win_hit - rep_hit)
                    # coverage-normalised: SHARE of the model's bucket-predictions
                    win_share = sum(1 for v in pdims if v == winner) / len(pdims)
                    rep_share = sum(1 for v in pdims if v == fval) / len(pdims)
                    a["ws"] += win_share
                    a["rs"] += rep_share
                    samples_share[m].append(win_share - rep_share)
            if scored_any:
                n_forks += 1
                if any(s["drug"] != h for s in matched):
                    n_cross += 1
                else:
                    n_same += 1
                for m in MODELS:
                    if m not in engaged:
                        continue
                    fa = fork_acc[m]
                    fa["forks"] += 1
                    if not f_rep[m]:
                        fa["avoid_uncond"] += 1   # silence also "avoids" — see caveat
                    if engaged[m]:
                        fa["engaged"] += 1
                        if not f_rep[m]:
                            fa["avoid_eng"] += 1
                        if f_win[m]:
                            fa["won"] += 1

    print(f"failed-trial decisions evaluated: {n_forks} forks "
          f"({n_cross} have a cross-drug same-mechanism winner, {n_same} same-drug-only)")
    print(f"holdouts: {', '.join(HOLDOUTS)}\n")

    # FAILED-TRIAL AVOIDANCE + WINNER-HIT (per fork; intuitive headline)
    print("FAILED-TRIAL AVOIDANCE (of failed designs, frac NOT reproduced) + WINNER-HIT:")
    print(f"{'model':14} {'avoid%(eng)':>11} {'winner-hit%':>12} {'avoid%(uncond)':>15} "
          f"{'engaged/forks':>14}")
    print("-" * 70)
    av = []
    for m in MODELS:
        fa = fork_acc[m]
        if not fa["forks"]:
            continue
        a_eng = fa["avoid_eng"] / fa["engaged"] if fa["engaged"] else 0.0
        won = fa["won"] / fa["engaged"] if fa["engaged"] else 0.0
        a_unc = fa["avoid_uncond"] / fa["forks"]
        av.append((m, a_eng, won, a_unc, fa["engaged"], fa["forks"]))
    for m, a_eng, won, a_unc, eng, forks in sorted(av, key=lambda x: -x[1]):
        print(f"{m:14} {a_eng*100:10.1f}% {won*100:11.1f}% {a_unc*100:14.1f}% "
              f"{f'{eng}/{forks}':>14}")
    print("(avoid%(eng) conditions on the model predicting something in that disease; "
          "pair with winner-hit% — success = avoided the failure AND proposed the winner)\n")

    # PRIMARY: coverage-normalised NET SHARE (volume-invariant)
    print("COVERAGE-NORMALISED  NET SHARE = (winner-share - repeat-share) among the "
          "model's own bucket-predictions:")
    print(f"{'model':14} {'trials/win':>11} {'NET share':>11} {'95% CI':>18} {'n':>5}")
    print("-" * 64)
    summ = []
    for m in MODELS:
        tot = sum(x["tot"] for x in acc[m].values())
        if not tot:
            continue
        net_share = (sum(x["ws"] for x in acc[m].values())
                     - sum(x["rs"] for x in acc[m].values())) / tot
        lo, hi = bootstrap_ci(samples_share[m])
        cov = coverage[m][0] / coverage[m][1] if coverage[m][1] else 0
        summ.append((m, cov, net_share, lo, hi, tot))
    for m, cov, ns, lo, hi, tot in sorted(summ, key=lambda x: -x[2]):
        print(f"{m:14} {cov:>10.1f} {ns*100:+10.1f}% [{lo:+6.1f},{hi:+6.1f}] {tot:>5}")

    # SECONDARY: raw binary NET (not volume-controlled)
    print("\nraw binary NET (win-rep), NOT volume-controlled:")
    print(f"{'model':14} {'winner%':>8} {'repeat%':>8} {'NET':>8} {'95% CI':>16}")
    print("-" * 58)
    summary = []
    for m in MODELS:
        rep = sum(x["rep"] for x in acc[m].values())
        win = sum(x["win"] for x in acc[m].values())
        tot = sum(x["tot"] for x in acc[m].values())
        if not tot:
            continue
        lo, hi = bootstrap_ci(samples[m])
        summary.append((m, win / tot, rep / tot, (win - rep) / tot, lo, hi))
    for m, w, r, net, lo, hi in sorted(summary, key=lambda x: -x[3]):
        print(f"{m:14} {w*100:7.1f}% {r*100:7.1f}% {net*100:+7.1f}% "
              f"[{lo:+5.1f},{hi:+5.1f}]")

    # per-dimension breakdown for the top contrast (biomarker)
    print("\nper-dimension NET (winner-repeat):")
    alldims = sorted({k for m in MODELS for k in acc[m]})
    print(f"  {'model':14} " + " ".join(f"{dd[:7]:>8}" for dd in alldims))
    for m in MODELS:
        if not acc[m]:
            continue
        cells = []
        for dd in alldims:
            x = acc[m].get(dd)
            net = (x["win"] - x["rep"]) / x["tot"] * 100 if x and x["tot"] else None
            cells.append(f"{net:+7.0f}%" if net is not None else "     -  ")
        print(f"  {m:14} " + " ".join(cells))

    Path("results").mkdir(exist_ok=True)
    Path("results/avoid_failed_trial.json").write_text(json.dumps(
        {m: acc[m] for m in MODELS}, indent=2))
    print("\n-> results/avoid_failed_trial.json")


if __name__ == "__main__":
    main()
