#!/usr/bin/env python3
"""Regenerate appendix per-dimension + Pareto figures from canonical all_metrics_embedding.json."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
d=json.load(open("results/all_metrics_canonical.json"))
OUT=[Path("docs/paper/camera_ready_submission/figures_canonical"),Path("figures_canonical")]
for o in OUT: o.mkdir(parents=True,exist_ok=True)
DISP={"PT-IQL":"IQL","SFT":"BC","RW-BC":"RW-BC","LR-BC":"LR-BC","base":"Qwen-2.5-7B","gemini":"Gemini","claude":"Claude","gpt-5.4":"GPT-5.4"}
COL={"PT-IQL":"#0b3d1f","RW-BC":"#41ab5d","LR-BC":"#1b6e3a","SFT":"#a8d5a2","base":"#9d9d9d","gemini":"#f5b300","claude":"#fc8d59","gpt-5.4":"#2563eb"}
# --- per-dimension ---
FIELDS=["indication","phase","strategy","primary_endpoint_type","study_type","masking","enrollment_bucket","comparator","combo_partners"]
ARMS=["PT-IQL","RW-BC","LR-BC","SFT","base","gemini"]
x=np.arange(len(FIELDS)); w=0.13
fig,ax=plt.subplots(figsize=(11,4))
for i,m in enumerate(ARMS):
    vals=[d[m]["perfield"].get(f,0) for f in FIELDS]
    ax.bar(x+(i-2.5)*w, vals, w, label=DISP.get(m,m), color=COL[m], zorder=2)
ax.set_xticks(x); ax.set_xticklabels([f.replace("_"," ")[:10] for f in FIELDS],fontsize=8,rotation=25)
ax.set_ylabel("per-field F1 (embedding)"); ax.set_title("Per-dimension agreement (post-Aug-2025, n=24)",fontsize=11.5)
ax.legend(fontsize=8,ncol=6); ax.grid(axis="y",color="#eee",zorder=0)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
for o in OUT:
    for ext in ("png","pdf"): fig.savefig(o/f"fig_app_perdim_v3.{ext}",dpi=150,bbox_inches="tight")
plt.close()
# --- Pareto: Indication F1 vs Strict F1 (FULL held-out set, n=432) — matches the text/caption ---
import matplotlib.lines as mlines
hn=json.load(open("results/headline_numbers_canonical.json"))  # full-set Ind/Strict per system, incl IQL
# (key, display, color, marker)  circle=baseline, square=agent, diamond=offline adapter
PTS=[
    ("random","Random","#cfcfcf","o"),
    ("base","Qwen-2.5-7B","#9d9d9d","o"),
    ("GPT-5.4 agent","GPT-5.4 agent","#2563eb","s"),
    ("Opus 4.5 agent","Opus 4.5 agent","#fc8d59","s"),
    ("Gemini 3.1 Pro agent","Gemini 3.1 Pro agent","#f5b300","s"),
    ("Qwen3-235B agent","Qwen3-235B agent","#7b5cc4","s"),
    ("BC","BC","#a8d5a2","D"),
    ("RW-BC","RW-BC","#41ab5d","D"),
    ("LR-BC","LR-BC","#1b6e3a","D"),
    ("PT-IQL","IQL","#0b3d1f","D"),
]
fig,ax=plt.subplots(figsize=(10.5,6.4))
for k,lab,c,mk in PTS:
    if k not in hn: continue
    ind=hn[k]["full"][0]; st=hn[k]["full"][2]
    ax.scatter(ind,st,s=180,c=c,marker=mk,edgecolors="#333333",linewidths=0.6,zorder=3)
    ax.annotate(lab,(ind,st),fontsize=10,xytext=(5,4),textcoords="offset points",zorder=4)
ax.set_xlabel("Indication F1 (%)"); ax.set_ylabel("Strict F1 (%)")
ax.set_title("Indication F1 vs Strict F1 across all evaluated systems (full held-out set, $n=432$)",fontsize=12)
ax.grid(color="#e6e6e6",zorder=1); ax.set_axisbelow(True)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
handles=[mlines.Line2D([0],[0],marker="o",color="w",markerfacecolor="#9d9d9d",markeredgecolor="#333",markersize=10,label="Random / non-FT prompt baseline"),
         mlines.Line2D([0],[0],marker="s",color="w",markerfacecolor="#2563eb",markeredgecolor="#333",markersize=10,label="Tool-using agent"),
         mlines.Line2D([0],[0],marker="D",color="w",markerfacecolor="#41ab5d",markeredgecolor="#333",markersize=10,label="Offline-trained model")]
ax.legend(handles=handles,loc="upper left",frameon=False,fontsize=10.5)
for o in OUT:
    for ext in ("png","pdf"): fig.savefig(o/f"fig_app_pareto_v3.{ext}",dpi=200,bbox_inches="tight")
print("WROTE fig_app_perdim_v3 + fig_app_pareto_v3 (Ind-vs-Strict, full n=432, incl IQL)")
