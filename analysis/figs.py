"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import s, diffs, ROOT, TASKS

F = os.path.join(ROOT, "figs"); os.makedirs(F, exist_ok=True)
CK = {1: "#1d4ed8", 2: "#0d9488", 3: "#ca8a04", 5: "#dc2626"}
ST = [750, 1500, 3000, 4500, 9000]

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for k in [1, 2, 3, 5]:
    xs = [st for st in ST if s("push", k, 128, 300, 10, st=st) is not None]
    ax[0].plot(xs, [s("push", k, 128, 300, 10, st=st) for st in xs], "o-", ms=3.5, color=CK[k], label=f"{k}-block loss" if k > 1 else "one-step loss")
ax[0].set_xscale("log"); ax[0].set_xticks(ST); ax[0].set_xticklabels([str(x) for x in ST], fontsize=7)
ax[0].set_xlabel("training steps"); ax[0].set_ylabel("planning success (push)")
ax[0].set_title("(a) gain at 1500 steps, gone by 4500", fontsize=9); ax[0].legend(fontsize=7, frameon=False)
c4 = [(t, w, n, H) for t in TASKS for w in [64, 128] for n in [60, 300] for H in [5, 10]]
for j, st in enumerate([1500, 4500]):
    for i, k in enumerate([2, 3]):
        d = diffs(k, 1, st, c4); x = j * 3 + i
        ax[1].scatter(np.full(len(d), x) + np.linspace(-0.25, 0.25, len(d)), d, s=10, color=CK[k], alpha=0.8)
        ax[1].plot([x - 0.35, x + 0.35], [d.mean()] * 2, color="k", lw=1.5)
ax[1].axhline(0, color="grey", lw=0.8)
ax[1].set_xticks([0, 1, 3, 4]); ax[1].set_xticklabels(["2-block\n1500", "3-block\n1500", "2-block\n4500", "3-block\n4500"], fontsize=7)
ax[1].set_ylabel("success minus one-step loss"); ax[1].set_title("(b) 16 settings per column, bar = mean", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_main.png"), dpi=150); plt.close(fig)

cells = [(t, w, H) for t in TASKS for w in [64, 128] for H in [5, 10]]
labs = ["one-step\n1500", "2-block\n1500", "3-block\n1500", "one-step\nbatch x3", "one-step\nsteps x3"]
vals = [[s(t, 1, w, 300, H) for t, w, H in cells], [s(t, 2, w, 300, H) for t, w, H in cells], [s(t, 3, w, 300, H) for t, w, H in cells],
        [s(t, 1, w, 300, H, sfx="-b768") for t, w, H in cells], [s(t, 1, w, 300, H, st=4500) for t, w, H in cells]]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].bar(range(5), [np.mean(v) for v in vals], color=["#1d4ed8", "#0d9488", "#ca8a04", "#93c5fd", "#1e3a8a"])
for i, v in enumerate(vals): ax[0].scatter(np.full(len(v), i), v, s=6, color="k", alpha=0.5)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(labs, fontsize=6.5); ax[0].set_ylabel("planning success")
ax[0].set_title("(a) same extra compute, 8 settings", fontsize=9)
for k in [1, 3]:
    for t, ls in [("push", "-"), ("wind", "--")]:
        xs = [st for st in ST if s(t, k, 128, 300, 5, st=st) is not None]
        ax[1].plot(xs, [s(t, k, 128, 300, 5, "val_loss", st=st) for st in xs], ls, marker="o", ms=3, color=CK[k], label=f"{t}, {'one-step' if k == 1 else '3-block'}")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_yticks([0.04, 0.06, 0.1, 0.2, 0.3]); ax[1].set_yticklabels(["0.04", "0.06", "0.10", "0.20", "0.30"]); ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[1].set_xticks(ST); ax[1].set_xticklabels([str(x) for x in ST], fontsize=7)
ax[1].set_xlabel("training steps"); ax[1].set_ylabel("one-step validation error")
ax[1].set_title("(b) multi-step loss ends with higher error", fontsize=9); ax[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_compute.png"), dpi=150); plt.close(fig)
print("figs written")
