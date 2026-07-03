#!/usr/bin/env python3
"""Re-score AR rollouts AND their static counterparts with the CANONICAL scorer (TAU=0.62),
so static-vs-AR is on identical footing (fixes the 0.5-vs-0.62 threshold mismatch).

Static = data/derived/eval_finetuned_temporal/*_predictions.jsonl (oracle history).
AR     = data/derived/eval_autoregressive/{arm}__{drug}__rollout.jsonl (own history).
Both scored window-by-window, paired greedily by indication embedding, at TAU=0.62.
Reports IndF1 / Strict / Field-match% per arm, mean over the 5 single-drug holdouts.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from bootstrap_ci import parse
from soft_score import vec, cos

TAU = 0.62
CAT = ["phase","strategy","study_type","allocation","masking","n_arms_bucket","enrollment_bucket","region","primary_endpoint_type"]
ALLF = ["indication"] + CAT + ["trial_description","comparator","combo_partners"]
DRUGS = ["tagrisso","gleevec","imbruvica","keytruda","opdivo"]
FT = Path("data/derived/eval_canonical")
AR = Path("data/derived/eval_canonical_ar")

# arm -> (static prediction filename template, AR rollout prefix)
ARMS = {
    "Qwen-2.5-7B": ("base_temporal_6_biospec_holdout_{d}_predictions.jsonl", "base"),
    "BC":          ("temporal_6_len16k_holdout_{d}_predictions.jsonl",       "sft"),
    "RW-BC":       ("temporal_6_biospec_holdout_{d}_predictions.jsonl",      "rw-bc"),
    "LR-BC":       ("temporal_6_biolearn_holdout_{d}_predictions.jsonl",     "lr-bc"),
    "IQL":         ("temporal_6_bioiql_holdout_{d}_predictions.jsonl",       "pt-iql"),
}
def em(a, b): return cos(vec(str(a)), vec(str(b))) >= TAU
def pair(P, G):
    P = [t for t in P if isinstance(t, dict)]; G = [t for t in G if isinstance(t, dict)]
    used = set(); pairs = []
    for p in P:
        best = -1; bj = -1
        for j, g in enumerate(G):
            if j in used: continue
            c = cos(vec(str(p.get("indication",""))), vec(str(g.get("indication",""))))
            if c > best: best = c; bj = j
        if bj >= 0: used.add(bj); pairs.append((p, G[bj], best))
    return pairs, len(P), len(G)

def score_rows(rows):
    indf1, strict, soft = [], [], []
    for r in rows:
        pred = parse(r.get("predicted", {}))
        gt = r.get("ground_truth", {}); gt = gt if isinstance(gt, dict) and "trials" in gt else parse(gt)
        if "trials" not in gt: continue
        if "trials" not in pred: pred = {"trials": []}
        P = pred.get("trials", []); G = gt.get("trials", [])
        pairs, nP, nG = pair(P, G)
        ind_hits = sum(1 for _, _, c in pairs if c >= TAU)
        pr = ind_hits/nP if nP else 0; rc = ind_hits/nG if nG else 0
        indf1.append(2*pr*rc/(pr+rc) if (pr+rc) else 0)
        st = 0; sv = []
        for pp, gg, c in pairs:
            fhit = {}
            for f in CAT: fhit[f] = (str(pp.get(f,"")).lower() == str(gg.get(f,"")).lower())
            for f in ["indication","trial_description","comparator"]: fhit[f] = em(pp.get(f,""), gg.get(f,""))
            pc = [x for x in (pp.get("combo_partners") or []) if str(x).strip()]
            gc = [x for x in (gg.get("combo_partners") or []) if str(x).strip()]
            fhit["combo_partners"] = (not pc and not gc) or (bool(pc) and bool(gc) and any(em(a,b) for a in pc for b in gc))
            sv.append(sum(fhit[f] for f in ALLF)/len(ALLF))
            if fhit["indication"] and fhit["phase"] and fhit["strategy"]: st += 1
        soft.append(np.mean(sv) if sv else 0)
        strict.append(2*(st/nP)*(st/nG)/((st/nP)+(st/nG)) if (nP and nG and (st/nP+st/nG)>0) else 0)
    g = lambda x: round(np.mean(x)*100, 1) if x else 0.0
    return g(indf1), g(strict), g(soft), len(indf1)

def load(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else None

print(f"{'arm':13} | {'STATIC Ind/Strict/Field':>26} | {'AR Ind/Strict/Field':>26} | {'IndF1 drop':>10}")
results = {}
for arm, (stmpl, arpfx) in ARMS.items():
    si, ss, sf, sn = [], [], [], 0
    ai, as_, af, an = [], [], [], 0
    for d in DRUGS:
        srows = load(FT / stmpl.format(d=d))
        arows = load(AR / f"{arpfx}__{d}__rollout.jsonl")
        if srows:
            i, st, fl, n = score_rows(srows); si.append(i); ss.append(st); sf.append(fl); sn += n
        if arows:
            i, st, fl, n = score_rows(arows); ai.append(i); as_.append(st); af.append(fl); an += n
    S = (np.mean(si), np.mean(ss), np.mean(sf)) if si else (0,0,0)
    A = (np.mean(ai), np.mean(as_), np.mean(af)) if ai else (0,0,0)
    results[arm] = {"static": S, "ar": A}
    print(f"{arm:13} | {S[0]:6.1f} {S[1]:6.1f} {S[2]:6.1f}        | {A[0]:6.1f} {A[1]:6.1f} {A[2]:6.1f}        | {A[0]-S[0]:+10.1f}")
json.dump(results, open("results/ar_canonical_062.json","w"), indent=2, default=float)
print("AR_CANONICAL_DONE")
