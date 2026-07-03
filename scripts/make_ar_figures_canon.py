#!/usr/bin/env python3
"""Regenerate AR figures from NEW enriched rollouts: (1) summary = static vs AR Indication F1 per arm;
(2) compounding = AR Indication F1 vs window index (trajectory). Labels BC/RW-BC/LR-BC/IQL."""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,"scripts")
from bootstrap_ci import parse
from soft_score import vec,cos
AR=Path("data/derived/eval_canonical_ar"); FT=Path("data/derived/eval_canonical"); TAU=0.62
DRUGS=["tagrisso","gleevec","imbruvica","keytruda","opdivo"]
ARMS=[("base","Qwen-2.5-7B","#9d9d9d"),("sft","BC","#a8d5a2"),("rw-bc","RW-BC","#41ab5d"),("lr-bc","LR-BC","#1b6e3a"),("pt-iql","IQL","#0b3d1f")]
def indf1(pred,gt):
    P=[t.get("indication","") for t in pred.get("trials",[]) if isinstance(t,dict)];G=[t.get("indication","") for t in gt.get("trials",[]) if isinstance(t,dict)]
    if not P or not G:return 0.0
    used=set();h=0
    for p in P:
        bj=-1;bc=-1
        for j,g in enumerate(G):
            if j in used:continue
            c=cos(vec(str(p)),vec(str(g)))
            if c>bc:bc=c;bj=j
        if bj>=0:used.add(bj);h+=1 if bc>=TAU else 0
    pr,rc=h/len(P),h/len(G);return 2*pr*rc/(pr+rc) if(pr+rc)else 0
def static_file(arm,d):
    return {"base":FT/f"base_temporal_6_biospec_holdout_{d}_predictions.jsonl","sft":FT/f"temporal_6_len16k_holdout_{d}_predictions.jsonl","rw-bc":FT/f"temporal_6_biospec_holdout_{d}_predictions.jsonl","lr-bc":FT/f"temporal_6_biolearn_holdout_{d}_predictions.jsonl","pt-iql":FT/f"temporal_6_bioiql_holdout_{d}_predictions.jsonl"}[arm]
# Summary bars: READ canonical numbers (ar_canonical_062.json) so the figure == Table 3 exactly.
# Trajectory (compounding) is recomputed per-window for shape only.
CANON=json.load(open("results/ar_canonical_062.json"))
KEYMAP={"base":"Qwen-2.5-7B","sft":"BC","rw-bc":"RW-BC","lr-bc":"LR-BC","pt-iql":"IQL"}  # IndF1 = index 0
ar_mean={};stat_mean={};traj={}
for arm,lab,c in ARMS:
    k=KEYMAP[arm]
    stat_mean[arm]=CANON[k]["static"][0]; ar_mean[arm]=CANON[k]["ar"][0]
    byidx={}
    for d in DRUGS:
        f=AR/f"{arm}__{d}__rollout.jsonl"
        if f.exists():
            for r in (json.loads(x) for x in f.read_text().splitlines() if x.strip()):
                gt=r.get("ground_truth",{});gt=gt if isinstance(gt,dict) and "trials" in gt else parse(gt); pred=parse(r.get("predicted",{}))
                if "trials" not in gt:continue
                if "trials" not in pred:pred={"trials":[]}
                s=indf1(pred,gt); byidx.setdefault(r.get("window_idx",0),[]).append(s)
    traj[arm]=byidx
OUT=[Path("docs/paper/camera_ready_submission/figures_canonical"),Path("figures_canonical")]
for o in OUT:o.mkdir(parents=True,exist_ok=True)
# --- summary: static vs AR ---
labs=[l for _,l,_ in ARMS];cols=[c for _,_,c in ARMS];x=np.arange(len(ARMS));w=0.38
fig,ax=plt.subplots(figsize=(7,4))
ax.bar(x-w/2,[stat_mean[a] for a,_,_ in ARMS],w,label="Static (oracle history)",color="#cccccc",zorder=2)
ax.bar(x+w/2,[ar_mean[a] for a,_,_ in ARMS],w,label="Autoregressive (own history)",color=cols,zorder=2)
ax.set_xticks(x);ax.set_xticklabels(labs);ax.set_ylabel("Indication F1 (embedding)");ax.set_title("Static vs autoregressive rollout (5 single-drug holdouts)",fontsize=11.5)
ax.legend(fontsize=9);ax.grid(axis="y",color="#eee",zorder=0)
for sp in("top","right"):ax.spines[sp].set_visible(False)
for o in OUT:
    for e in("png","pdf"):fig.savefig(o/f"fig_app_ar_summary_v3.{e}",dpi=150,bbox_inches="tight")
plt.close()
# --- compounding: AR IndF1 vs window idx (smoothed) ---
fig,ax=plt.subplots(figsize=(7,4))
for arm,lab,c in ARMS:
    idxs=sorted(traj[arm]);ys=[np.mean(traj[arm][i])*100 for i in idxs]
    if len(ys)>3: ys=np.convolve(ys,np.ones(3)/3,mode='same')
    ax.plot(idxs,ys,label=lab,color=c,linewidth=2)
ax.set_xlabel("Window index (autoregressive step)");ax.set_ylabel("Indication F1 (embedding)");ax.set_title("Compounding error under autoregressive rollout",fontsize=11.5)
ax.legend(fontsize=9);ax.grid(color="#eee",zorder=0)
for sp in("top","right"):ax.spines[sp].set_visible(False)
for o in OUT:
    for e in("png","pdf"):fig.savefig(o/f"fig_app_ar_compounding_v3.{e}",dpi=150,bbox_inches="tight")
print("static:",{a:round(stat_mean[a],1) for a,_,_ in ARMS})
print("AR:    ",{a:round(ar_mean[a],1) for a,_,_ in ARMS})
print("WROTE fig_app_ar_summary_v3 + fig_app_ar_compounding_v3")
