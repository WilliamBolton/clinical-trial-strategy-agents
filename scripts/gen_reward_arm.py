#!/usr/bin/env python3
"""Generate reward-weighted training splits for the trial-level reward sweep.

The training example is a WINDOW; reward enters as a per-window oversampling weight
(the same {window_id: weight} seam RW-BC / offline-RL use). This script computes that
weight from TRIAL-LEVEL signals: it uses a per-trial specified reward (attributed to
the window in which each trial started).

--reward selects the design:
  agg       window weight = clip(0.1,3, 0.5 + MEAN per-trial OUTCOME reward)
            per-trial: +1 success/completed, -1 failure/terminated, 0 unknown.
            Derived-only (trial_outcomes) — no raw dependency, runs for every drug.
  spec_rev  per-trial SPECIFIED reward = 2*approval_cited - 1*failed
            + log1p(revenue attributed via approval->pivotal split); MEAN -> window.
  learned   fit a features->spec_rev regression on TRAIN trials, predict each trial's
            reward from its features, MEAN -> window (learns the objective from features).

Weights are fit over TRAIN drugs only; the held-out drug's windows are unweighted test.
Mirrors train_offline_rl.py's split handling. CPU-only.

Usage:
  uv run python scripts/gen_reward_arm.py --reward agg --all
  uv run python scripts/gen_reward_arm.py --reward spec_rev --holdout opdivo
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import date
from pathlib import Path

from trial_data.eval.approval_linker import build_acronym_map, extract_approvals_from_raw
from trial_data.eval.decision_evaluator import build_trial_schema_dict, load_program_data
from trial_data.eval.finetune import (
    SplitConfig,
    build_all_episodes,
    export_jsonl,
    split_episodes,
)
from trial_data.storage.layout import StorageLayout

MODE = "temporal_6"
TEMPORAL_CUTOFF = date(2024, 9, 1)
SPONSOR_HOLDOUTS = {
    "astrazeneca": ["tagrisso", "lynparza", "imfinzi", "calquence"],
    "checkpoint": ["keytruda", "opdivo", "yervoy", "tecentriq", "imfinzi", "bavencio"],
}
SINGLE = ["tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo"]
# Standardise weights to a common oversampling scale (matches existing RW-BC ~1.8 mean)
# so arms differ only in reward SHAPE, not magnitude (avoids the weight-scale confound).
TARGET_MEAN = 1.6
SPREAD = 0.7
BIO = re.compile(r"pd-?l1|egfr|\balk\b|her2|braf|kras|\bmsi\b|brca|\btmb\b|t790m|g12c|v600", re.I)
FEAT_NAMES = ["bias", "phase", "biomarker", "combo", "log_enroll", "endpoint_OS", "novel"]


def _outcome(slug_data, nct: str) -> str:
    return (slug_data.outcomes.get(nct, {}).get("overall_outcome") or "").lower()


def _featurize(t) -> list[float]:
    sd = build_trial_schema_dict(t, None, "")
    ind = str(sd.get("indication") or "")
    ph = " ".join(getattr(t, "phases", None) or [])
    n = (getattr(t, "enrollment", None).count if getattr(t, "enrollment", None) else 0) or 0
    return [
        1.0,
        3.0 if "Phase 3" in ph else (2.0 if "Phase 2" in ph else 1.0),
        1.0 if BIO.search(ind) else 0.0,
        1.0 if sd.get("combo_partners") else 0.0,
        math.log1p(n),
        1.0 if sd.get("primary_endpoint_type") == "OS" else 0.0,
        1.0 if sd.get("strategy") in ("indication_expansion", "combination_expansion") else 0.0,
    ]


def _revenue_credit(slug: str, d, approvals) -> dict[str, float]:
    """approval->pivotal-trial revenue attribution (peak annual revenue split
    recency-weighted across approvals, then equally across pivotal trials); log1p-scaled."""
    appr = [a for a in approvals if a.pivotal_nct_ids]
    if not appr:
        return {}
    names = {d.asset.name.lower()} | {s.lower() for s in (d.asset.synonyms or [])}
    by_year: dict[str, float] = {}
    for r in d.revenue or []:
        if not any(n and n in str(r.get("product_name", "")).lower() for n in names):
            continue
        m = re.search(r"(20\d\d)", str(r.get("period", "")))
        if m:
            by_year[m.group(1)] = by_year.get(m.group(1), 0.0) + float(r.get("revenue_usd") or 0)
    peak = max(by_year.values()) if by_year else 0.0
    if peak <= 0:
        return {}
    appr_sorted = sorted(appr, key=lambda a: a.approval_date)
    weights = list(range(1, len(appr_sorted) + 1))
    wsum = sum(weights)
    credit: dict[str, float] = {}
    for a, w in zip(appr_sorted, weights):
        per = peak * w / wsum / len(a.pivotal_nct_ids)
        for nct in a.pivotal_nct_ids:
            credit[nct] = credit.get(nct, 0.0) + per
    return {nct: math.log1p(v) for nct, v in credit.items()}


def _trial_rewards(slug: str, layout: StorageLayout, reward: str) -> tuple[dict, dict, list, list]:
    """Return (per-nct trial reward, per-nct features, X_rows, y_rows) for a drug."""
    d = load_program_data(slug, layout)
    approved: set[str] = set()
    rev_credit: dict[str, float] = {}
    if reward in ("spec_rev", "learned"):
        raw = Path("data/raw") / slug
        if raw.exists():
            appr = extract_approvals_from_raw(raw, build_acronym_map(d.trials))
            approved = {n for a in appr for n in a.pivotal_nct_ids}
            rev_credit = _revenue_credit(slug, d, appr)
    tr: dict[str, float] = {}
    feats: dict[str, list[float]] = {}
    rows_x, rows_y = [], []
    for nct, t in d.trials.items():
        o = _outcome(d, nct)
        if reward == "agg":
            if o in ("success", "completed"):
                r = 1.0
            elif o in ("failure", "terminated"):
                r = -1.0
            else:
                r = 0.0
        else:  # spec_rev / learned target
            appr_c = 2.0 if nct in approved else 0.0
            fail = 1.0 if o in ("failure", "terminated") else 0.0
            r = appr_c + rev_credit.get(nct, 0.0) - fail
        tr[nct] = r
        f = _featurize(t)
        feats[nct] = f
        if reward == "learned" and o in ("success", "completed", "failure", "terminated"):
            rows_x.append(f)
            rows_y.append(r)
    return tr, feats, rows_x, rows_y


def build_weights(train_slugs: list[str], layout: StorageLayout, reward: str) -> dict[str, float]:
    """{window_id: weight} from mean per-trial reward, over TRAIN drugs only."""
    # learned: fit one regression across all train trials, then predict
    coef = None
    if reward == "learned":
        import numpy as np
        allx, ally = [], []
        per_drug = {}
        for slug in train_slugs:
            tr, feats, rx, ry = _trial_rewards(slug, layout, reward)
            per_drug[slug] = (tr, feats)
            allx += rx
            ally += ry
        if allx:
            coef, *_ = np.linalg.lstsq(np.array(allx), np.array(ally), rcond=None)
    # Pass 1: raw per-window reward = mean of its trials' rewards.
    raw: dict[str, float] = {}
    for slug in train_slugs:
        eps_by_slug = build_all_episodes([slug], layout, mode=MODE, context_level=2)
        episodes = eps_by_slug.get(slug, [])
        if reward == "learned":
            import numpy as np
            tr, feats = per_drug[slug]
            pred = ({nct: float(np.array(f) @ coef) for nct, f in feats.items()}
                    if coef is not None else {})
        else:
            tr, feats, _, _ = _trial_rewards(slug, layout, reward)
            pred = None
        for ep in episodes:
            ncts = [a.nct_id for a in ep.window_actions]
            if not ncts:
                continue
            src = pred if reward == "learned" else tr
            vals = [src.get(n, 0.0) for n in ncts]
            raw[ep.episode_id] = sum(vals) / len(vals)
    # Pass 2: STANDARDISE to a fixed oversampling scale so arms differ only in SHAPE,
    # not magnitude (the weight-scale confound). z-score -> centre TARGET_MEAN, clip [0.1,3].
    if not raw:
        return {}
    vals = list(raw.values())
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
    return {wid: max(0.1, min(3.0, TARGET_MEAN + SPREAD * (r - mu) / sd))
            for wid, r in raw.items()}


def split_config(split: str, slugs: list[str]) -> SplitConfig:
    if split == "temporal_split":
        return SplitConfig(cutoff_date=TEMPORAL_CUTOFF, mode=MODE, context_level=2, slugs=slugs)
    held = SPONSOR_HOLDOUTS.get(split, [split])
    return SplitConfig(held_out_slugs=held, mode=MODE, context_level=2, slugs=slugs)


def run_one(split: str, layout: StorageLayout, slugs: list[str], reward: str) -> None:
    episodes = build_all_episodes(slugs, layout, mode=MODE, context_level=2)
    sp = split_episodes(episodes, split_config(split, slugs))
    weights = build_weights(sp.train_slugs, layout, reward)
    tag = {"agg": "aggrwd", "spec_rev": "specrev", "learned": "learnedrwd"}[reward]
    out_dir = Path(f"data/finetuning/temporal_6_{tag}_holdout_{split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train = export_jsonl(
        sp.train, out_dir / "train.jsonl", context_level=2, reward_weights=weights)
    n_test = export_jsonl(sp.test, out_dir / "test.jsonl", context_level=2)
    n_matched = sum(1 for ep in sp.train if ep.episode_id in weights)
    wvals = [weights[ep.episode_id] for ep in sp.train if ep.episode_id in weights]
    (out_dir / "split_config.json").write_text(json.dumps({
        "split": split, "reward_method": tag, "reward": reward,
        "train": n_train, "test": n_test, "train_windows_weighted": n_matched,
        "weight_mean": round(sum(wvals) / len(wvals), 3) if wvals else 0,
    }, indent=2))
    print(f"[{split}] {tag}: train={n_train} ({n_matched} wt, mean_w="
          f"{sum(wvals) / len(wvals):.2f}) test={n_test} -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reward", choices=["agg", "spec_rev", "learned"], required=True)
    ap.add_argument("--holdout")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.WARNING)
    layout = StorageLayout()
    import os
    slugs = sorted(d for d in os.listdir("assets") if (Path("assets") / d).is_dir())
    splits = SINGLE + list(SPONSOR_HOLDOUTS) + ["temporal_split"] if args.all else [args.holdout]
    if not args.all and not args.holdout:
        ap.error("provide --holdout or --all")
    for split in splits:
        run_one(split, layout, slugs, args.reward)


if __name__ == "__main__":
    main()
