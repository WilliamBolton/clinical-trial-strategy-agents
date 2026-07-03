#!/usr/bin/env python3
"""Bootstrap 95% CIs on Indication-F1 over decision windows (reviewer ask: cppT21 / Cp1T).

IndF1 uses substring indication matching (no embeddings), so this is fast and offline. We slice the
post-cutoff temporal_split (the headline contamination-clean cell), compute per-window IndF1 for each
model, and bootstrap-resample windows (B=2000) to get the mean + 95% CI, plus the per-trial-vs-SFT
and adapter-vs-best-agent GAP CIs (paired bootstrap).

Run: uv run python scripts/bootstrap_ci.py
"""

from __future__ import annotations

import ast
import json
import re
from datetime import date
from pathlib import Path

import numpy as np

PRED = Path("data/derived/eval_finetuned_temporal")
BPRED = Path("data/derived/eval_baselines")
SPLIT_TEST = Path("data/finetuning/temporal_6_temporal_split/test.jsonl")
# Contamination cutoff. Default Qwen-2.5 (2024-09-01, clean for the FT backbone). Set
# CUTOFF=gpt5 (or an ISO date) for the stricter post-Aug-2025 slice that is clean for the
# frontier agents too. Env: CUTOFF=qwen|gpt5|YYYY-MM-DD.
import os as _os  # noqa: E402
_CUT = _os.environ.get("CUTOFF", "qwen").strip().lower()
if _CUT in ("qwen", ""):
    QWEN = date(2024, 9, 1)
elif _CUT in ("gpt5", "gpt-5", "aug2025", "aug-2025"):
    QWEN = date(2025, 8, 31)
else:
    QWEN = date.fromisoformat(_CUT)
DATE_RE = re.compile(r"It is (\d{4}-\d{2}-\d{2})")
B = 2000
SEED = 42

# label -> prediction file (temporal_split). Per-trial arms are at 4096 here (preview).
MODELS = {
    "base": "base_temporal_6_temporal_split_predictions.jsonl",
    "base (enriched)": "base_temporal_6_biospec_holdout_temporal_split_predictions.jsonl",
    "SFT(BC)": "temporal_6_len16k_temporal_split_predictions.jsonl",
    "RW-BC (per-trial spec)": "temporal_6_biospec_holdout_temporal_split_predictions.jsonl",
    "LR-BC (per-trial learned)": "temporal_6_biolearn_holdout_temporal_split_predictions.jsonl",
    "PT-IQL (per-trial adv)": "temporal_6_bioiql_holdout_temporal_split_predictions.jsonl",
}
AGENTS = {
    "gpt-5.4 agent": "temporal_6_temporal_split_gpt-5.4_L3_predictions.jsonl",
    "gemini agent": "temporal_6_temporal_split_google_gemini-3.1-pro-preview_L3_predictions.jsonl",
    "claude agent": "temporal_6_temporal_split_anthropic_claude-opus-4.5_L3_predictions.jsonl",
    "qwen3-235b agent": "temporal_6_temporal_split_qwen_qwen3-235b-a22b-thinking-2507_L3_predictions.jsonl",
}

STAGE = re.compile(r"\b(metastatic|advanced|recurrent|stage [ivx]+|early|locally advanced|1l|2l|first.line|second.line)\b", re.I)
STOP = {"cancer", "carcinoma", "tumor", "tumour", "neoplasm", "the", "of", "and", "with", "in", "a"}


def parse(o):
    if isinstance(o, dict):
        # Already-parsed prediction.
        if "trials" in o:
            return o
        # Eval stored unparseable raw output (e.g. base model wraps JSON in ```json fences)
        # as {"raw": "..."}; fall through to string extraction below.
        if "raw" in o:
            o = o["raw"]
        else:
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


def norm(s: str) -> str:
    s = STAGE.sub(" ", str(s).lower())
    toks = [t for t in re.split(r"[^a-z0-9+]+", s) if t and t not in STOP]
    return " ".join(toks)


def ind_match(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def window_indf1(pred: dict, gt: dict) -> float:
    P = [t.get("indication", "") for t in pred.get("trials", []) if isinstance(t, dict)]
    G = [t.get("indication", "") for t in gt.get("trials", []) if isinstance(t, dict)]
    if not P or not G:
        return 0.0
    usedG = set()
    hits = 0
    for p in P:
        for j, g in enumerate(G):
            if j in usedG:
                continue
            if ind_match(p, g):
                usedG.add(j)
                hits += 1
                break
    prec = hits / len(P) if P else 0.0
    rec = hits / len(G) if G else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def per_window(fn: str, in_dir: Path, dates: list, raw_gt_field=False) -> list[float]:
    p = in_dir / fn
    if not p.exists():
        return []
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    out = []
    for i, r in enumerate(rows):
        if i >= len(dates) or dates[i] is None or dates[i] <= QWEN:
            continue
        pred = parse(r.get("predicted", {}))
        gt = r.get("ground_truth", {})
        gt = gt if isinstance(gt, dict) and "trials" in gt else parse(gt)
        if "trials" not in pred:
            pred = {"trials": []}
        if "trials" not in gt:
            continue
        out.append(window_indf1(pred, gt))
    return out


def get_dates() -> list:
    ds = []
    for line in SPLIT_TEST.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        u = next((m["content"] for m in d.get("messages", []) if m.get("role") == "user"), "")
        m = DATE_RE.search(u)
        ds.append(date.fromisoformat(m.group(1)) if m else None)
    return ds


def ci(vals: np.ndarray, rng) -> tuple[float, float, float]:
    if len(vals) == 0:
        return (float("nan"),) * 3
    boot = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)]
    return float(vals.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    rng = np.random.default_rng(SEED)
    dates = get_dates()
    print(f"post-Qwen-cutoff windows in temporal_split (n by model below)\n")
    print(f"{'model':20}{'IndF1':>8}{'95% CI':>18}{'n':>5}")
    print("-" * 51)
    scores = {}
    for lbl, fn in MODELS.items():
        v = np.array(per_window(fn, PRED, dates))
        scores[lbl] = v
        m, lo, hi = ci(v, rng)
        print(f"{lbl:20}{m*100:7.1f}%  [{lo*100:5.1f}, {hi*100:5.1f}]{len(v):>5}")
    for lbl, fn in AGENTS.items():
        v = np.array(per_window(fn, BPRED, dates))
        scores[lbl] = v
        m, lo, hi = ci(v, rng)
        print(f"{lbl:20}{m*100:7.1f}%  [{lo*100:5.1f}, {hi*100:5.1f}]{len(v):>5}")

    # paired gap CIs (align by window index over the same post-cutoff set)
    def gap_ci(a, b):
        va, vb = scores.get(a), scores.get(b)
        if va is None or vb is None or len(va) != len(vb) or len(va) == 0:
            return None
        d = va - vb
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
        return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

    print("\nGAPS (paired bootstrap):")
    for a, b in [("per-trial learned", "SFT(BC)"), ("per-trial spec", "SFT(BC)"),
                 ("per-trial learned", "gpt-5.4 agent"), ("SFT(BC)", "gpt-5.4 agent")]:
        g = gap_ci(a, b)
        if g:
            print(f"  {a} - {b}: {g[0]*100:+.1f}  [{g[1]*100:+.1f}, {g[2]*100:+.1f}]")
    print("\nNOTE: preview on CURRENT data (per-trial arms @4096); the 16384 re-run will refine these.")


if __name__ == "__main__":
    main()
