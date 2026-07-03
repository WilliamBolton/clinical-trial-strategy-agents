#!/usr/bin/env python3
"""Embedding-based INDICATION scoring for the headline temporal_split (call it "Embed-F1").

NB: distinct from the paper's "Soft Dim" (soft_dim_score = fraction of the 13 NON-indication schema
fields matched). This metric is about the indication string only.

The substring Indication-F1 penalizes paraphrase/abbreviation (agent says "CLL/SLL", GT says
"Chronic Lymphocytic Leukemia" -> 0 even though identical disease). Soft matching uses OpenAI
text-embedding-3-small cosine similarity, so CLL ~ Chronic Lymphocytic Leukemia counts.

Reports, per model on the post-cutoff temporal_split:
  - Embed-F1  : same greedy bipartite match as Indication-F1 but a pred-GT pair MATCHES if cosine >= TAU
  - SimRecall: continuous mean best-cosine per GT indication (the paper's "Soft" recall flavor)

CUTOFF env (qwen|gpt5|ISO) and TAU env (default 0.62) supported. Embeddings cached on disk via the
evaluator's cache. Run: CUTOFF=gpt5 uv run python scripts/soft_score.py
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_ci import parse  # noqa: E402
from trial_data.eval.decision_evaluator import _embed_text, prewarm_indication_embeddings  # noqa: E402

PRED = Path("data/derived/eval_finetuned_temporal")
BPRED = Path("data/derived/eval_baselines")
SPLIT_TEST = Path("data/finetuning/temporal_6_temporal_split/test.jsonl")
DATE_RE = re.compile(r"It is (\d{4}-\d{2}-\d{2})")
TAU = float(os.environ.get("TAU", "0.62"))
_CUT = os.environ.get("CUTOFF", "qwen").strip().lower()
CUTOFF = (date(2024, 9, 1) if _CUT in ("qwen", "")
          else date(2025, 8, 31) if _CUT in ("gpt5", "aug2025")
          else date.fromisoformat(_CUT))

MODELS = {
    "base (enriched)": (PRED, "base_temporal_6_biospec_holdout_temporal_split_predictions.jsonl"),
    "SFT (BC)": (PRED, "temporal_6_len16k_temporal_split_predictions.jsonl"),
    "RW-BC": (PRED, "temporal_6_biospec_holdout_temporal_split_predictions.jsonl"),
    "LR-BC": (PRED, "temporal_6_biolearn_holdout_temporal_split_predictions.jsonl"),
    "PT-IQL": (PRED, "temporal_6_bioiql_holdout_temporal_split_predictions.jsonl"),
    "gpt-5.4 agent": (BPRED, "temporal_6_temporal_split_gpt-5.4_L3_predictions.jsonl"),
    "gemini agent": (BPRED, "temporal_6_temporal_split_google_gemini-3.1-pro-preview_L3_predictions.jsonl"),
    "claude agent": (BPRED, "temporal_6_temporal_split_anthropic_claude-opus-4.5_L3_predictions.jsonl"),
    "qwen3-235b agent": (BPRED, "temporal_6_temporal_split_qwen_qwen3-235b-a22b-thinking-2507_L3_predictions.jsonl"),
}


def get_dates():
    ds = []
    for line in SPLIT_TEST.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        u = next((m["content"] for m in d.get("messages", []) if m.get("role") == "user"), "")
        m = DATE_RE.search(u)
        ds.append(date.fromisoformat(m.group(1)) if m else None)
    return ds


def inds(d):
    return [str(t.get("indication", "")) for t in d.get("trials", []) if isinstance(t, dict) and t.get("indication")]


_vec_cache: dict[str, np.ndarray | None] = {}


def vec(s: str):
    if s not in _vec_cache:
        e = _embed_text(s)
        _vec_cache[s] = np.asarray(e, dtype=float) if e else None
    return _vec_cache[s]


def cos(a, b):
    if a is None or b is None:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def window_soft(pred, gt):
    P, G = inds(pred), inds(gt)
    if not P or not G:
        return 0.0, 0.0
    sims = np.array([[cos(vec(p), vec(g)) for g in G] for p in P])  # |P| x |G|
    # Embed-F1: greedy match pairs with cos >= TAU
    used, hits = set(), 0
    for i in range(len(P)):
        order = np.argsort(-sims[i])
        for j in order:
            if j in used:
                continue
            if sims[i][j] >= TAU:
                used.add(j)
                hits += 1
            break
    prec = hits / len(P)
    rec = hits / len(G)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    sim_recall = float(sims.max(axis=0).mean())  # best pred-sim per GT, averaged
    return f1, sim_recall


def main():
    dates = get_dates()
    # prewarm: collect all indication strings to embed in one batch
    alltext = set()
    for d, fn in MODELS.values():
        p = d / fn
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            alltext.update(inds(parse(r.get("predicted", {}))))
            gt = r.get("ground_truth", {})
            gt = gt if isinstance(gt, dict) and "trials" in gt else parse(gt)
            alltext.update(inds(gt))
    try:
        n = prewarm_indication_embeddings(sorted(t for t in alltext if t))
        print(f"prewarmed {n} new embeddings ({len(alltext)} unique strings)\n")
    except Exception as e:
        print(f"prewarm skipped ({type(e).__name__}: {e}); embedding lazily\n")

    print(f"Soft scoring temporal_split, cutoff={CUTOFF}, TAU={TAU}\n")
    print(f"{'model':18}{'Embed-F1':>9}{'SimRecall':>11}{'n':>5}")
    print("-" * 43)
    out = {}
    for lbl, (d, fn) in MODELS.items():
        p = d / fn
        if not p.exists():
            print(f"{lbl:18}{'MISSING':>9}")
            continue
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        f1s, srs = [], []
        for i, r in enumerate(rows):
            if i >= len(dates) or dates[i] is None or dates[i] <= CUTOFF:
                continue
            pred = parse(r.get("predicted", {}))
            gt = r.get("ground_truth", {})
            gt = gt if isinstance(gt, dict) and "trials" in gt else parse(gt)
            if "trials" not in gt:
                continue
            if "trials" not in pred:
                pred = {"trials": []}
            f1, sr = window_soft(pred, gt)
            f1s.append(f1)
            srs.append(sr)
        m_f1 = sum(f1s) / len(f1s) * 100 if f1s else 0.0
        m_sr = sum(srs) / len(srs) * 100 if srs else 0.0
        out[lbl] = {"embed_f1": round(m_f1, 1), "sim_recall": round(m_sr, 1), "n": len(f1s)}
        print(f"{lbl:18}{m_f1:8.1f}%{m_sr:10.1f}%{len(f1s):>5}")
    Path("results").mkdir(exist_ok=True)
    Path(f"results/soft_score_{_CUT}.json").write_text(json.dumps(out, indent=2))
    print(f"\n-> results/soft_score_{_CUT}.json")


if __name__ == "__main__":
    main()
