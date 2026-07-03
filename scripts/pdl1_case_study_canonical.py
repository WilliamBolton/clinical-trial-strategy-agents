#!/usr/bin/env python3
"""PD-L1 biomarker case study (rebuts reviewer JnzM: "none of the agents reproduced the
biomarker-enrichment decision involving PD-L1").

At the 1L NSCLC decision points for Keytruda (KEYNOTE-024 — PD-L1 TPS>=50% selected, SUCCEEDED)
and Opdivo (CheckMate-026 — all-comers, FAILED), print the ground-truth indication and each model's
predicted indication for that window, flagging whether the prediction expresses PD-L1 selection.

Run: uv run python scripts/pdl1_case_study.py
"""
from __future__ import annotations
import ast, json, re
from datetime import date
from pathlib import Path

PRED = Path("data/derived/eval_canonical")
BPRED = Path("data/derived/eval_baselines")
PDL1 = re.compile(r"pd-?l1|tps|cps|≥\s*\d|>=\s*\d|\b\d+\s*%|expression|positive|selected|enrich", re.I)
NSCLC = re.compile(r"non.?small|nsclc|lung", re.I)
FIRSTLINE = re.compile(r"\b1l\b|first.line|untreated|treatment.naive|naive", re.I)

DRUGS = {
    "keytruda": {"split": "holdout_keytruda", "trial": "KEYNOTE-024 (PD-L1 TPS>=50% 1L NSCLC, SUCCEEDED)"},
    "opdivo":   {"split": "holdout_opdivo",   "trial": "CheckMate-026 (all-comers 1L NSCLC, FAILED)"},
}
# label -> filename template ({s}=split suffix); fine-tuned in PRED, agents in BPRED.
# PAPER-CONSISTENT arms (corrected per-trial): RW-BC=biospec, LR-BC=biolearn, IQL=bioiql.
FT = {
    "Qwen-2.5-7B": ("base_temporal_6_biospec_{s}_predictions.jsonl", PRED),
    "BC": ("temporal_6_len16k_{s}_predictions.jsonl", PRED),
    "RW-BC": ("temporal_6_biospec_{s}_predictions.jsonl", PRED),
    "LR-BC": ("temporal_6_biolearn_{s}_predictions.jsonl", PRED),
    "IQL": ("temporal_6_bioiql_{s}_predictions.jsonl", PRED),
    "gpt-5.4 agent": ("temporal_6_{s}_gpt-5.4_L3_predictions.jsonl", BPRED),
    "gemini agent": ("temporal_6_{s}_google_gemini-3.1-pro-preview_L3_predictions.jsonl", BPRED),
}


def parse(o):
    if isinstance(o, dict):
        return o
    s = str(o)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    c = m.group(1) if m else s[s.find("{"):s.rfind("}") + 1]
    for ld in (json.loads, ast.literal_eval):
        try:
            d = ld(c)
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {"trials": []}


def inds(d):
    return [t.get("indication", "") for t in d.get("trials", []) if isinstance(t, dict)]


def find_window(split):
    """Index of the window whose GT has a 1L NSCLC trial (the KEYNOTE-024/CheckMate-026 decision)."""
    # use SFT predictions file (has ground_truth per window in test order)
    p = PRED / f"temporal_6_len16k_{split}_predictions.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    best = None
    for i, r in enumerate(rows):
        gt = r.get("ground_truth", {})
        gt = gt if isinstance(gt, dict) and "trials" in gt else parse(gt)
        for ind in inds(gt):
            if NSCLC.search(ind) and FIRSTLINE.search(ind):
                return i, gt
            if NSCLC.search(ind) and best is None:
                best = (i, gt)
    return best if best else (None, None)


def main():
    for drug, meta in DRUGS.items():
        split = meta["split"]
        idx, gt = find_window(split)
        print("=" * 78)
        print(f"{drug.upper()} — {meta['trial']}")
        if idx is None:
            print("  (no NSCLC window found in holdout test set)\n")
            continue
        gt_inds = inds(gt)
        print(f"  window #{idx}  GROUND TRUTH indications: {gt_inds}")
        print(f"  {'model':16}{'predicted indication(s)':52}{'PD-L1?':>7}")
        print("  " + "-" * 74)
        for lbl, (tmpl, d) in FT.items():
            fp = d / tmpl.format(s=split)
            if not fp.exists():
                print(f"  {lbl:16}(no file)")
                continue
            rows = [json.loads(x) for x in fp.read_text().splitlines() if x.strip()]
            if idx >= len(rows):
                print(f"  {lbl:16}(window out of range)")
                continue
            pred = parse(rows[idx].get("predicted", {}))
            pinds = inds(pred)
            joined = "; ".join(pinds)[:50] or "(none)"
            pdl1 = "YES" if PDL1.search(joined) else "no"
            print(f"  {lbl:16}{joined:52}{pdl1:>7}")
        print()
    print("Reviewer JnzM: 'none of the agents reproduced the PD-L1 biomarker-enrichment decision.'")
    print("This table shows which models DO express PD-L1 selection at the decision point.")


if __name__ == "__main__":
    main()
