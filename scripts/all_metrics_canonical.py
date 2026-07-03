#!/usr/bin/env python3
"""Canonical Table-1 metrics. Embedding-matched free-text + exact categorical,
post-Aug-2025 cross-split eval. EVERY model (FT arms, base, frontier agents) is
scored against the SAME canonical enriched GT, joined by decision_date — so the
comparison is consistent even though FT/base preds carry canonical GT inline and
agent preds carry the older GT.

Reads:
  FT/base preds : data/derived/eval_canonical/   (canonical adapters)
  agent preds   : data/derived/eval_baselines/   (date-joined to canonical GT)
  canonical GT  : data/finetuning_canonical_enriched/temporal_6_len16k_holdout_{s}/test.jsonl
Outputs: results/all_metrics_canonical.json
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
GPT5 = date(2025, 8, 31)
DATE_RE = re.compile(r"It is (\d{4}-\d{2}-\d{2})")
SPLITS = ["temporal_split", "tagrisso", "gleevec", "imbruvica", "keytruda", "opdivo", "astrazeneca", "checkpoint"]
CAT = ["phase", "strategy", "study_type", "allocation", "masking", "n_arms_bucket", "enrollment_bucket", "region", "primary_endpoint_type"]
TAU = 0.62
ALLF = ["indication"] + CAT + ["trial_description", "comparator", "combo_partners"]


def canon_test(s):
    """Canonical test.jsonl for split s (GT identical across arms; use BC/len16k)."""
    return CANON / f"temporal_6_len16k_holdout_{s}" / "test.jsonl"


def gt_by_date(s):
    """{date -> GT trials} from the canonical test set."""
    out, order = {}, []
    f = canon_test(s)
    if not f.exists():
        return out, order
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        msgs = d.get("messages", [])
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
        out[dt] = g.get("trials", [])
        order.append(dt)
    return out, order


def em(a, b):
    if not a and not b:
        return True
    if not a or not b:
        return False
    return cos(vec(str(a)), vec(str(b))) >= TAU


def pair(P, G):  # greedy by indication embed cos
    P = [t for t in P if isinstance(t, dict)]
    G = [t for t in G if isinstance(t, dict)]
    used, pairs = set(), []
    for p in P:
        best, bj = -1, -1
        for j, g in enumerate(G):
            if j in used:
                continue
            c = cos(vec(str(p.get("indication", ""))), vec(str(g.get("indication", ""))))
            if c > best:
                best, bj = c, j
        if bj >= 0:
            used.add(bj)
            pairs.append((p, G[bj], best))
    return pairs, len(P), len(G)


def ft_name(model, s):
    t = {
        "PT-IQL": f"temporal_6_bioiql_holdout_{s}_predictions.jsonl",
        "LR-BC": f"temporal_6_biolearn_holdout_{s}_predictions.jsonl",
        "RW-BC": f"temporal_6_biospec_holdout_{s}_predictions.jsonl",
        "SFT": f"temporal_6_len16k_holdout_{s}_predictions.jsonl",
        "base": f"base_temporal_6_biospec_holdout_{s}_predictions.jsonl",
    }
    return FT / t[model] if model in t else None


def agent_name(model, s):
    hk = "temporal_split" if s == "temporal_split" else f"holdout_{s}"
    aid = {"gemini": "google_gemini-3.1-pro-preview", "gpt-5.4": "gpt-5.4", "claude": "anthropic_claude-opus-4.5", "qwen3-235b": "qwen_qwen3-235b-a22b-thinking-2507"}[model]
    return BL / f"temporal_6_{hk}_{aid}_L3_predictions.jsonl"


def iter_rows(model, s):
    """Yield (date, pred_dict) for split s. FT/base: index->canonical date. Agents: row decision_date."""
    if model in ("PT-IQL", "LR-BC", "RW-BC", "SFT", "base"):
        p = ft_name(model, s)
        if p is None or not p.exists():
            return
        _, order = gt_by_date(s)  # canonical test order == pred row order
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        for i, r in enumerate(rows):
            if i >= len(order):
                break
            yield order[i], parse(r.get("predicted", {}))
    else:
        p = agent_name(model, s)
        if not p.exists():
            return
        for x in p.read_text().splitlines():
            if not x.strip():
                continue
            r = json.loads(x)
            ds = r.get("decision_date")
            if not ds:
                continue
            yield date.fromisoformat(str(ds)[:10]), parse(r.get("predicted", {}))


out = {}
windows = {}  # model -> {(split,date): {"ind":..,"strict":..,"soft":..}} for paired CIs
for model in ["PT-IQL", "LR-BC", "RW-BC", "SFT", "base", "gemini", "claude", "gpt-5.4", "qwen3-235b"]:
    indf1 = []; strict = []; soft = []; prec = []; rec = []; npred = []; ngt = []
    fieldhit = {f: [0, 0] for f in ALLF}
    windows[model] = {}
    for s in SPLITS:
        gtmap, _ = gt_by_date(s)
        for dt, pred in iter_rows(model, s):
            if dt is None or dt <= GPT5:
                continue
            if dt not in gtmap:
                continue  # window not in canonical test (membership drift)
            G = gtmap[dt]
            if "trials" not in pred:
                pred = {"trials": []}
            P = pred.get("trials", [])
            pairs, nP, nG = pair(P, G)
            npred.append(nP); ngt.append(nG)
            ind_hits = sum(1 for _, _, c in pairs if c >= TAU)
            pr = ind_hits / nP if nP else 0
            rc = ind_hits / nG if nG else 0
            prec.append(pr); rec.append(rc)
            indf1.append(2 * pr * rc / (pr + rc) if (pr + rc) else 0)
            st = 0; softvals = []
            for pp, gg, c in pairs:
                fhit = {}
                for f in CAT:
                    fhit[f] = (str(pp.get(f, "")).lower() == str(gg.get(f, "")).lower())
                for f in ["indication", "trial_description", "comparator"]:
                    fhit[f] = em(pp.get(f, ""), gg.get(f, ""))
                pc = [x for x in (pp.get("combo_partners") or []) if str(x).strip()]
                gc = [x for x in (gg.get("combo_partners") or []) if str(x).strip()]
                fhit["combo_partners"] = (not pc and not gc) or (bool(pc) and bool(gc) and any(em(a, b) for a in pc for b in gc))
                for f in ALLF:
                    fieldhit[f][0] += int(fhit[f]); fieldhit[f][1] += 1
                softvals.append(sum(fhit.values()) / len(ALLF))
                if fhit["indication"] and fhit["phase"] and fhit["strategy"]:
                    st += 1
            soft.append(np.mean(softvals) if softvals else 0)
            strict.append(2 * (st / nP) * (st / nG) / ((st / nP) + (st / nG)) if (nP and nG and (st / nP + st / nG) > 0) else 0)
            windows[model][(s, dt)] = {"ind": indf1[-1], "strict": strict[-1], "soft": soft[-1]}
    g = lambda x: round(np.mean(x) * 100, 1) if x else 0.0
    out[model] = {
        "IndF1": g(indf1), "Soft": g(soft), "Strict": g(strict), "Prec": g(prec), "Rec": g(rec),
        "n": len(indf1), "mean_pred": round(np.mean(npred), 1) if npred else 0,
        "mean_gt": round(np.mean(ngt), 1) if ngt else 0,
        "perfield": {f: round(fieldhit[f][0] / fieldhit[f][1] * 100, 1) if fieldhit[f][1] else 0 for f in ALLF},
    }
    print(f"{model:8} Ind{out[model]['IndF1']} Soft{out[model]['Soft']} Strict{out[model]['Strict']} P{out[model]['Prec']} R{out[model]['Rec']} sizes{out[model]['mean_pred']}/{out[model]['mean_gt']} n{out[model]['n']}")

json.dump(out, open("results/all_metrics_canonical.json", "w"), indent=2)

# ---- bootstrap CIs (percentile, 2000 iters) + paired arm comparisons ----
rng = np.random.default_rng(0)


def boot_ci(vals, B=2000):
    if not vals:
        return (0.0, 0.0, 0.0)
    a = np.array(vals, float)
    means = [rng.choice(a, len(a), replace=True).mean() for _ in range(B)]
    return (round(a.mean() * 100, 1), round(np.percentile(means, 2.5) * 100, 1), round(np.percentile(means, 97.5) * 100, 1))


print("\n=== 95% bootstrap CIs (Ind / Strict / Field-match) ===")
cis = {}
for model in out:
    iv = [windows[model][k]["ind"] for k in windows[model]]
    sv = [windows[model][k]["strict"] for k in windows[model]]
    fv = [windows[model][k]["soft"] for k in windows[model]]
    cis[model] = {"Ind": boot_ci(iv), "Strict": boot_ci(sv), "Field": boot_ci(fv), "n": len(iv)}
    c = cis[model]
    print(f"  {model:8} Ind {c['Ind'][0]} [{c['Ind'][1]},{c['Ind'][2]}] | Strict {c['Strict'][0]} [{c['Strict'][1]},{c['Strict'][2]}] | Field {c['Field'][0]} [{c['Field'][1]},{c['Field'][2]}] (n={c['n']})")

# paired bootstrap: is RW-BC > each other arm on Ind / Field? (shared windows)
print("\n=== paired bootstrap deltas vs RW-BC (Ind, Field), P(RW-BC>other) ===")
base_m = "RW-BC"
for other in ["PT-IQL", "LR-BC", "SFT", "base", "gpt-5.4", "claude", "gemini"]:
    shared = sorted(set(windows[base_m]) & set(windows[other]))
    if not shared:
        continue
    for metric in ["ind", "soft"]:
        d = np.array([windows[base_m][k][metric] - windows[other][k][metric] for k in shared], float)
        wins = np.mean([rng.choice(d, len(d), replace=True).mean() > 0 for _ in range(2000)])
        lab = "Ind" if metric == "ind" else "Field"
        print(f"  RW-BC vs {other:8} {lab}: meanΔ={round(d.mean()*100,1):+5} P(RW-BC>)= {wins:.2f} (n={len(shared)})")

json.dump(cis, open("results/all_cis_canonical.json", "w"), indent=2)
print("ALLMETRICS_CANONICAL_DONE")
