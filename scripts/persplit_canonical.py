#!/usr/bin/env python3
"""Per-split canonical Indication F1 (full held-out set per split) for ALL models
(4 offline arms + base + 3 frontier agents) -> results/persplit_canonical.json,
schema {model: {split: IndF1}} consumed by make_persplit_fig.py and the per-split table.
Scored against canonical enriched GT, joined by date (FT/base by test order, agents by decision_date).
"""
import json, re, sys
from datetime import date
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from bootstrap_ci import parse
from soft_score import vec, cos

FT = Path("data/derived/eval_canonical")
BL = Path("data/derived/eval_baselines")
CANON = Path("data/finetuning_canonical_enriched")
DATE_RE = re.compile(r"It is (\d{4}-\d{2}-\d{2})")
SPLITS = ["tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo", "astrazeneca", "checkpoint", "temporal_split"]
TAU = 0.62
# FT arms + base read from eval_canonical (test-order aligned); agents from eval_baselines (decision_date).
FT_TAG = {"PT-IQL": "bioiql", "RW-BC": "biospec", "LR-BC": "biolearn", "SFT": "len16k"}
AGENT_ID = {"gpt-5.4": "gpt-5.4", "gemini": "google_gemini-3.1-pro-preview", "claude": "anthropic_claude-opus-4.5", "qwen3-235b": "qwen_qwen3-235b-a22b-thinking-2507"}


def hk(s):
    return "temporal_split" if s == "temporal_split" else f"holdout_{s}"


def gt_by_date(s):
    out, order = {}, []
    f = CANON / f"temporal_6_len16k_holdout_{s}" / "test.jsonl"
    if not f.exists():
        return out, order
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l); msgs = d.get("messages", [])
        u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
        m = DATE_RE.search(u)
        if not m:
            continue
        dt = date.fromisoformat(m.group(1))
        try:
            g = json.loads(a)
        except json.JSONDecodeError:
            g = {"trials": []}
        out[dt] = g.get("trials", []); order.append(dt)
    return out, order


def indf1(pred, G):
    P = [t for t in pred.get("trials", []) if isinstance(t, dict)]
    G = [t for t in G if isinstance(t, dict)]
    used, hits = set(), 0
    for p in P:
        best, bj = -1.0, -1
        for j, g in enumerate(G):
            if j in used:
                continue
            c = cos(vec(str(p.get("indication", ""))), vec(str(g.get("indication", ""))))
            if c > best:
                best, bj = c, j
        if bj >= 0:
            used.add(bj)
            if best >= TAU:
                hits += 1
    nP, nG = len(P), len(G)
    pr = hits / nP if nP else 0; rc = hits / nG if nG else 0
    return 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0


def rows_for(model, s):
    """Yield (date, pred) for split s."""
    gtmap, order = gt_by_date(s)
    if model in FT_TAG:
        p = FT / f"temporal_6_{FT_TAG[model]}_holdout_{s}_predictions.jsonl"
        if not p.exists() or not order:
            return
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for i, r in enumerate(rows):
            if i < len(order):
                yield order[i], parse(r.get("predicted", {})), gtmap[order[i]]
    elif model == "base":
        p = FT / f"base_temporal_6_biospec_holdout_{s}_predictions.jsonl"
        if not p.exists() or not order:
            return
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for i, r in enumerate(rows):
            if i < len(order):
                yield order[i], parse(r.get("predicted", {})), gtmap[order[i]]
    else:
        p = BL / f"temporal_6_{hk(s)}_{AGENT_ID[model]}_L3_predictions.jsonl"
        if not p.exists():
            return
        for x in p.read_text().splitlines():
            if not x.strip():
                continue
            r = json.loads(x); ds = r.get("decision_date")
            if not ds:
                continue
            dt = date.fromisoformat(str(ds)[:10])
            if dt in gtmap:
                yield dt, parse(r.get("predicted", {})), gtmap[dt]


MODELS = ["PT-IQL", "RW-BC", "LR-BC", "SFT", "base", "gpt-5.4", "gemini", "claude", "qwen3-235b"]
out = {m: {} for m in MODELS}
for m in MODELS:
    for s in SPLITS:
        vals = [indf1(pred, G) for _, pred, G in rows_for(m, s)]
        out[m][s] = round(np.mean(vals) * 100, 1) if vals else None
    print(m, out[m])

json.dump(out, open("results/persplit_canonical.json", "w"), indent=2)
print("PERSPLIT_CANONICAL_DONE")
