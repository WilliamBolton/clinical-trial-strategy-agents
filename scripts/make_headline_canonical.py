#!/usr/bin/env python3
"""CANONICAL headline figure. Same plotting as make_headline_v4.py, but every model
(FT arms, base, frontier agents, GPT-5.4 state, random) is scored against the SAME
canonical enriched GT joined by decision_date — so the figure matches the verified
Table 1 (results/all_metrics_canonical.json). Outputs to figures_canonical/.
"""
import json, re, sys
from datetime import date
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from bootstrap_ci import parse
from soft_score import vec, cos

FT = Path("data/derived/eval_canonical")
BL = Path("data/derived/eval_baselines")
OLD = Path("data/derived/eval_finetuned_temporal")  # random baseline only
CANON = Path("data/finetuning_canonical_enriched")
OLDDATA = Path("data/finetuning")
OUT = Path("docs/paper/camera_ready_submission/figures_canonical"); OUT.mkdir(parents=True, exist_ok=True)
Path("figures_canonical").mkdir(exist_ok=True)
GPT5 = date(2025, 8, 31); DATE_RE = re.compile(r"It is (\d{4}-\d{2}-\d{2})")
SPLITS = ["temporal_split", "tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo", "astrazeneca", "checkpoint"]
TAU = 0.62
CAT = ["phase", "strategy", "study_type", "allocation", "masking", "n_arms_bucket", "enrollment_bucket", "region", "primary_endpoint_type"]
ALLF = ["indication"] + CAT + ["trial_description", "comparator", "combo_partners"]


def hk(s): return "temporal_split" if s == "temporal_split" else f"holdout_{s}"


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


def old_dates(s):
    f = OLDDATA / f"temporal_6_{hk(s)}" / "test.jsonl"
    if not f.exists():
        return []
    o = []
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l); u = next((m["content"] for m in d.get("messages", []) if m.get("role") == "user"), "")
        m = DATE_RE.search(u); o.append(date.fromisoformat(m.group(1)) if m else None)
    return o


def _em(a, b): return cos(vec(str(a)), vec(str(b))) >= TAU


def canonical(pred, gt):
    P = [t for t in pred.get("trials", []) if isinstance(t, dict)]
    G = [t for t in gt.get("trials", []) if isinstance(t, dict)]
    used, pairs = set(), []
    for p in P:
        best, bj = -1.0, -1
        for j, g in enumerate(G):
            if j in used:
                continue
            c = cos(vec(str(p.get("indication", ""))), vec(str(g.get("indication", ""))))
            if c > best:
                best, bj = c, j
        if bj >= 0:
            used.add(bj); pairs.append((p, G[bj], best))
    nP, nG = len(P), len(G)
    ind_hits = sum(1 for _, _, c in pairs if c >= TAU)
    pr = ind_hits / nP if nP else 0; rc = ind_hits / nG if nG else 0
    indf1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    st, sv = 0, []
    for pp, gg, c in pairs:
        fh = {f: (str(pp.get(f, "")).lower() == str(gg.get(f, "")).lower()) for f in CAT}
        for f in ["indication", "trial_description", "comparator"]:
            fh[f] = _em(pp.get(f, ""), gg.get(f, ""))
        pc = [x for x in (pp.get("combo_partners") or []) if str(x).strip()]
        gc = [x for x in (gg.get("combo_partners") or []) if str(x).strip()]
        fh["combo_partners"] = (not pc and not gc) or (bool(pc) and bool(gc) and any(_em(a, b) for a in pc for b in gc))
        sv.append(sum(fh[f] for f in ALLF) / len(ALLF))
        if fh["indication"] and fh["phase"] and fh["strategy"]:
            st += 1
    soft = float(np.mean(sv)) if sv else 0.0
    strict = 2 * (st / nP) * (st / nG) / ((st / nP) + (st / nG)) if (nP and nG and (st / nP + st / nG) > 0) else 0.0
    return indf1, soft, strict


def rows_for(model, s):
    """Yield (date, pred) for split s, scored later against canonical GT[date]."""
    sfx = "temporal_split" if s == "temporal_split" else f"holdout_{s}"
    if model in ("BC", "RW-BC", "LR-BC", "PT-IQL", "base"):
        nm = {"BC": f"temporal_6_len16k_holdout_{s}_predictions.jsonl",
              "RW-BC": f"temporal_6_biospec_holdout_{s}_predictions.jsonl",
              "LR-BC": f"temporal_6_biolearn_holdout_{s}_predictions.jsonl",
              "PT-IQL": f"temporal_6_bioiql_holdout_{s}_predictions.jsonl",
              "base": f"base_temporal_6_biospec_holdout_{s}_predictions.jsonl"}[model]
        p = FT / nm
        if not p.exists():
            return
        _, order = gt_by_date(s)
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for i, r in enumerate(rows):
            if i < len(order):
                yield order[i], parse(r.get("predicted", {}))
    elif model == "random":
        p = OLD / f"temporal_6_random_{sfx}_predictions.jsonl"
        if not p.exists():
            return
        dd = old_dates(s)
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for i, r in enumerate(rows):
            if i < len(dd) and dd[i]:
                yield dd[i], parse(r.get("predicted", {}))
    else:
        if model == "GPT-5.4 (state)":
            p = BL / f"temporal_6_{hk(s)}_gpt-5.4_L2_predictions.jsonl"
        else:
            aid = {"GPT-5.4 agent": "gpt-5.4", "Opus 4.5 agent": "anthropic_claude-opus-4.5",
                   "Gemini 3.1 Pro agent": "google_gemini-3.1-pro-preview",
                   "Qwen3-235B agent": "qwen_qwen3-235b-a22b-thinking-2507"}[model]
            p = BL / f"temporal_6_{hk(s)}_{aid}_L3_predictions.jsonl"
        if not p.exists():
            return
        for x in p.read_text().splitlines():
            if not x.strip():
                continue
            r = json.loads(x); ds = r.get("decision_date")
            if ds:
                yield date.fromisoformat(str(ds)[:10]), parse(r.get("predicted", {}))


def score(model):
    full = {"ind": [], "soft": [], "strict": []}; post = {"ind": [], "soft": [], "strict": []}
    for s in SPLITS:
        gtmap, _ = gt_by_date(s)
        for dt, pred in rows_for(model, s):
            if dt not in gtmap:
                continue
            if "trials" not in pred:
                pred = {"trials": []}
            iv, sv, st = canonical(pred, {"trials": gtmap[dt]})
            full["ind"].append(iv); full["soft"].append(sv); full["strict"].append(st)
            if dt > GPT5:
                post["ind"].append(iv); post["soft"].append(sv); post["strict"].append(st)
    g = lambda x: [round(np.mean(x[k]) * 100, 1) if x[k] else 0.0 for k in ("ind", "soft", "strict")]
    return g(full), g(post), len(full["ind"]), len(post["ind"])


SYS = [("random", "#d0d0d0"), ("base", "#9d9d9d"), ("GPT-5.4 (state)", "#93c4f5"),
       ("GPT-5.4 agent", "#2563eb"), ("Opus 4.5 agent", "#fc8d59"), ("Gemini 3.1 Pro agent", "#f5b300"),
       ("Qwen3-235B agent", "#7b5cc4"),
       ("BC", "#a8d5a2"), ("RW-BC", "#41ab5d"), ("LR-BC", "#1b6e3a"), ("PT-IQL", "#0b3d1f")]
data = []; NF = NPO = 0
for m, c in SYS:
    fv, pv, nf, npo = score(m); data.append((m, fv, pv, c)); print(f"{m:18} full{fv} post{pv} n={nf}/{npo}")
    if m == "BC":
        NF, NPO = nf, npo
json.dump({m: {"full": fv, "post": pv} for m, fv, pv, c in data}, open("results/headline_numbers_canonical.json", "w"), indent=2)

DISP = {"base": "Qwen-2.5-7B", "PT-IQL": "IQL", "random": "Random", "GPT-5.4 (state)": "GPT-5.4", "Qwen3-235B agent": "Qwen3-235B"}
mpl_metrics = ["Indication F1 (embedding)", "Strict F1", "Field-match %"]; COLIDX = [0, 2, 1]
labels = [DISP.get(d[0], d[0]) for d in data]; colors = [d[3] for d in data]
SEP = len(data) - 4 - 0.5
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2)); fig.subplots_adjust(hspace=0.55, wspace=0.12, top=0.84, bottom=0.07, left=0.16, right=0.98)
fig.suptitle("Indication F1 (embedding), Strict F1, Field-match % — full set and post-Aug-2025 subset", fontsize=12.5, y=0.98)
for row, (rk, sub, nlab) in enumerate([("full", f"(a) Full test set (n={NF})", NF), ("post", f"(b) Post-Aug-2025 (n={NPO})", NPO)]):
    for col in range(3):
        ax = axes[row][col]; y = list(range(len(data)))
        vals = [(d[1] if rk == "full" else d[2])[COLIDX[col]] for d in data]
        ax.barh(y, vals, color=colors, height=0.82, zorder=2); ax.invert_yaxis()
        ax.set_yticks(y); ax.set_yticklabels(labels if col == 0 else [""] * len(labels), fontsize=9)
        ax.set_title(mpl_metrics[col], fontsize=11); ax.tick_params(length=0)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.xaxis.grid(True, color="white", linewidth=1.1, zorder=3); ax.set_axisbelow(False)
        ax.axhline(SEP, linestyle=(0, (4, 4)), linewidth=0.8, color="#bbbbbb")
        xm = max(vals + [1]) * 1.18; ax.set_xlim(0, xm)
        for yi, v in zip(y, vals): ax.text(v + xm * 0.012, yi, f"{v:.1f}", va="center", fontsize=8.5)
    fig.text(0.02, 0.9 - row * 0.46, sub, fontsize=11, fontstyle="italic")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig0_headline_v4.{ext}", dpi=150, bbox_inches="tight")
    fig.savefig(Path("figures_canonical") / f"fig0_headline_v4.{ext}", dpi=150, bbox_inches="tight")
print("WROTE", OUT / "fig0_headline_v4.pdf")
