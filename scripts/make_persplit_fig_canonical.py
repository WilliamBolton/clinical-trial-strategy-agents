#!/usr/bin/env python3
"""Per-split figure from canonical persplit_canonical.json (== Table 2). Replaces stale fig3_per_split."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
d=json.load(open("results/persplit_canonical.json"))
OUT=[Path("docs/paper/camera_ready_submission/figures_canonical"),Path("figures_canonical")]
for o in OUT: o.mkdir(parents=True,exist_ok=True)
SPL=["tagrisso","gleevec","imbruvica","keytruda","opdivo","astrazeneca","checkpoint","temporal_split"]
# (data-key, display-label, color)
ARMS=[("PT-IQL","IQL","#0b3d1f"),("RW-BC","RW-BC","#41ab5d"),("LR-BC","LR-BC","#1b6e3a"),("SFT","BC","#a8d5a2")]
x=np.arange(len(SPL)); w=0.2
fig,ax=plt.subplots(figsize=(10,4))
for i,(m,lab,c) in enumerate(ARMS):
    vals=[d[m].get(s) or 0 for s in SPL]
    ax.bar(x+(i-1.5)*w, vals, w, label=lab, color=c, zorder=2)
ax.set_xticks(x); ax.set_xticklabels([s.replace("_split","").replace("temporal","temporal*")[:8] for s in SPL],fontsize=9,rotation=20)
ax.set_ylabel("Indication F1 (embedding)"); ax.set_title("Per-split Indication F1 — offline objectives (embedding-matched)",fontsize=11.5)
ax.legend(fontsize=9,ncol=4,loc="upper right"); ax.grid(axis="y",color="#eee",zorder=0)
for sp in ("top","right"): ax.spines[sp].set_visible(False)
for o in OUT:
    for ext in ("png","pdf"):
        fig.savefig(o/f"fig3_per_split.{ext}",dpi=150,bbox_inches="tight")
        fig.savefig(o/f"fig_app_persplit_v3.{ext}",dpi=150,bbox_inches="tight")
print("WROTE fig3_per_split + fig_app_persplit_v3 (canonical)")
