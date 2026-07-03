#!/usr/bin/env python3
"""Re-plot fig0_headline_v4 from cached results/headline_numbers_canonical.json (NO re-scoring),
only to restore the original descriptive suptitle with the metric renamed (Soft Dim -> Field-match %).
Pixel-identical to make_headline_canonical.py except the suptitle text/size."""
import json, shutil
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HN = json.load(open("results/headline_numbers_canonical.json"))
OUT = Path("docs/paper/camera_ready_submission/figures_canonical"); OUT.mkdir(parents=True, exist_ok=True)
Path("figures_canonical").mkdir(exist_ok=True)

# same order/colors as make_headline_canonical.py
SYS = [("random", "#d0d0d0"), ("base", "#9d9d9d"), ("GPT-5.4 (state)", "#93c4f5"),
       ("GPT-5.4 agent", "#2563eb"), ("Opus 4.5 agent", "#fc8d59"), ("Gemini 3.1 Pro agent", "#f5b300"),
       ("Qwen3-235B agent", "#7b5cc4"),
       ("BC", "#a8d5a2"), ("RW-BC", "#41ab5d"), ("LR-BC", "#1b6e3a"), ("PT-IQL", "#0b3d1f")]
data = [(m, HN[m]["full"], HN[m]["post"], c) for m, c in SYS if m in HN]
NF, NPO = 432, 24  # canonical window counts (subtitle labels)

DISP = {"base": "Qwen-2.5-7B", "PT-IQL": "IQL", "random": "Random", "GPT-5.4 (state)": "GPT-5.4", "Qwen3-235B agent": "Qwen3-235B"}
mpl_metrics = ["Indication F1 (embedding)", "Strict F1", "Field-match %"]; COLIDX = [0, 2, 1]
labels = [DISP.get(d[0], d[0]) for d in data]; colors = [d[3] for d in data]
SEP = len(data) - 4 - 0.5
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2)); fig.subplots_adjust(hspace=0.55, wspace=0.12, top=0.84, bottom=0.07, left=0.16, right=0.98)
# Restored original descriptive title, metric renamed Soft Dim -> Field-match %, ordered to match columns.
fig.suptitle("Indication F1, Strict F1, and Field-match % across the full held-out set and the post-August 2025 cutoff subset",
             fontsize=11, y=0.98)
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

# optional: also copy to an external location via env var POSTER_FIG_PATH
import os
_dest = os.environ.get("POSTER_FIG_PATH")
if _dest:
    shutil.copy(OUT / "fig0_headline_v4.pdf", _dest); print("COPIED to", _dest)
print("WROTE", OUT / "fig0_headline_v4.pdf")
