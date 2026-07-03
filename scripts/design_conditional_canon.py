import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,"scripts")
from bootstrap_ci import parse
from soft_score import vec, cos
TAU=0.62
PHASE=["phase"]
DESIGN=["strategy","study_type","allocation","masking","n_arms_bucket","enrollment_bucket",
        "combo_partners","comparator","region","primary_endpoint_type","secondary_endpoint_types"]
CAT_EXACT=["phase","strategy","study_type","allocation","masking","n_arms_bucket",
           "enrollment_bucket","region","primary_endpoint_type"]
FT=Path("data/derived/eval_canonical"); BL=Path("data/derived/eval_baselines")
S="temporal_split"
ARMS=[("Qwen-2.5-7B",FT/f"base_temporal_6_biospec_holdout_{S}_predictions.jsonl"),
      ("GPT-5.4 agent",BL/f"temporal_6_{S}_gpt-5.4_L3_predictions.jsonl"),
      ("BC",FT/f"temporal_6_len16k_holdout_{S}_predictions.jsonl"),
      ("RW-BC",FT/f"temporal_6_biospec_holdout_{S}_predictions.jsonl"),
      ("LR-BC",FT/f"temporal_6_biolearn_holdout_{S}_predictions.jsonl"),
      ("IQL",FT/f"temporal_6_bioiql_holdout_{S}_predictions.jsonl")]
def em(a,b): return cos(vec(str(a)),vec(str(b)))>=TAU
def pair(P,G):
    P=[t for t in P if isinstance(t,dict)];G=[t for t in G if isinstance(t,dict)];used=set();pr=[]
    for p in P:
        b=-1;bj=-1
        for j,g in enumerate(G):
            if j in used:continue
            c=cos(vec(str(p.get("indication",""))),vec(str(g.get("indication",""))))
            if c>b:b=c;bj=j
        if bj>=0 and b>=TAU: used.add(bj);pr.append((p,G[bj]))  # only INDICATION-MATCHED pairs
    return pr
def setmatch(p,g):
    ps={str(x).lower().strip() for x in (p or []) if str(x).strip()}
    gs={str(x).lower().strip() for x in (g or []) if str(x).strip()}
    if not ps and not gs: return True
    return bool(ps&gs)
print(f"{'arm':14}{'PHASE':>8}{'DESIGN':>9}{'pairs':>7}  (conditional accuracy on indication-matched pairs)")
for name,p in ARMS:
    if not p.exists(): print(f"{name}: MISSING"); continue
    ph=[];des=[];npair=0
    for line in p.read_text().splitlines():
        if not line.strip():continue
        r=json.loads(line); pred=parse(r.get("predicted",{})); gt=r.get("ground_truth",{})
        gt=gt if isinstance(gt,dict) and "trials" in gt else parse(gt)
        if "trials" not in gt:continue
        if "trials" not in pred:pred={"trials":[]}
        for pp,gg in pair(pred.get("trials",[]),gt.get("trials",[])):
            npair+=1
            ph.append(1.0 if str(pp.get("phase","")).lower()==str(gg.get("phase","")).lower() else 0.0)
            dh=[]
            for f in DESIGN:
                if f=="combo_partners" or f=="secondary_endpoint_types":
                    dh.append(1.0 if setmatch(pp.get(f),gg.get(f)) else 0.0)
                elif f=="comparator":
                    dh.append(1.0 if em(pp.get(f,"") or "",gg.get(f,"") or "") else 0.0)
                else:
                    dh.append(1.0 if str(pp.get(f,"")).lower()==str(gg.get(f,"")).lower() else 0.0)
            des.append(np.mean(dh))
    print(f"{name:14}{np.mean(ph)*100:7.1f}%{np.mean(des)*100:8.1f}%{npair:7d}")
