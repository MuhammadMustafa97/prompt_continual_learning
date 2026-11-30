"""Paper figures built from the saved result files.

Usage:  python figures/make_result_figures.py results figures
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8f98", "xtick.color": "#4a4f58", "ytick.color": "#4a4f58",
    "axes.labelcolor": "#191919", "text.color": "#191919",
    "pdf.fonttype": 42, "lines.linewidth": 1.6,
})
TEXT2 = "#666666"
GRID = "#e6e7ea"

# one fixed colour and marker per method, the same in every figure
STYLE = {
    "coda":       dict(label="CODA-Prompt", color="#257de0", marker="o"),
    "dualprompt": dict(label="DualPrompt",  color="#f47230", marker="s"),
    "l2p":        dict(label="L2P",         color="#00b894", marker="^"),
    "ncm":        dict(label="NCM (frozen, no training)", color="#f2a600", marker="D"),
}


def load(name):
    with open(RES / f"{name}.json") as fh:
        return json.load(fh)


def style_axes(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("saved", stem)


# ------------------------------------------------ 1. accuracy after each task, both datasets
runs = {
    "cifar100": dict(title="Split CIFAR-100 (10 tasks, 5 epochs/task)", ylim=(70, 100), joint="cifar100_T1_seq_finetune_joint_seed0",
                     files=dict(coda="cifar100_T10_coda_5ep_seed0", dualprompt="cifar100_T10_dualprompt_seed0",
                                l2p="cifar100_T10_l2p_seed0", ncm="cifar100_T10_ncm_seed0")),
    "imagenet_r": dict(title="Split ImageNet-R (10 tasks, 10 epochs/task)", ylim=(45, 95), joint="imagenet_r_T1_seq_finetune_joint10ep_seed0",
                       files=dict(coda="imagenet_r_T10_coda_10ep_seed0", dualprompt="imagenet_r_T10_dualprompt_10ep_seed0",
                                  l2p="imagenet_r_T10_l2p_10ep_seed0", ncm="imagenet_r_T10_ncm_seed0")),
}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for ax, (ds, cfg) in zip(axes, runs.items()):
    ends = []
    for m, fname in cfg["files"].items():
        curve = load(fname)["avg_acc_curve"]
        x = np.arange(1, len(curve) + 1)
        st = STYLE[m]
        ax.plot(x, curve, color=st["color"], marker=st["marker"], ms=3.6, mec="white", mew=0.6,
                label=st["label"], zorder=3)
        ends.append([curve[-1], curve[-1], st["color"]])
    joint = load(cfg["joint"])["final_avg_acc"]
    ax.axhline(joint, color="#5b6372", lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.text(10.9, joint + 0.6, f"joint training (upper bound) {joint:.1f}", fontsize=6.4, color=TEXT2, va="bottom", ha="right")
    # final-value labels, nudged apart so they never overlap
    ends.sort(key=lambda e: e[0])
    gap = 0.06 * (cfg["ylim"][1] - cfg["ylim"][0])
    for _ in range(100):  # push overlapping labels apart symmetrically
        for i in range(1, len(ends)):
            d = ends[i][1] - ends[i - 1][1]
            if d < gap:
                ends[i][1] += (gap - d) / 2
                ends[i - 1][1] -= (gap - d) / 2
    for val, ypos, col in ends:
        ax.text(10.25, ypos, f"{val:.1f}", fontsize=6.4, color="#191919", va="center")
    ax.set_title(cfg["title"], loc="left")
    ax.set_ylim(*cfg["ylim"])
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.7, 10.9)
    ax.set_xlabel("Number of tasks learned")
    style_axes(ax)
axes[0].set_ylabel("Average accuracy on seen tasks (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "accuracy_curves")

# ------------------------------------------------ 2. number of tasks (CIFAR-100, 5 epochs/task)
names = {"coda": "cifar100_T{T}_coda_5ep_seed0", "dualprompt": "cifar100_T{T}_dualprompt_seed0",
         "l2p": "cifar100_T{T}_l2p_seed0"}
Ts = [5, 10, 20]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
ax = axes[0]
for m, pattern in names.items():
    ys = [load(pattern.format(T=T))["final_avg_acc"] for T in Ts]
    st = STYLE[m]
    ax.plot(Ts, ys, color=st["color"], marker=st["marker"], ms=4, mec="white", mew=0.6, label=st["label"])
    ax.text(20.6, ys[-1] + {"dualprompt": 0.45, "l2p": -0.45}.get(m, 0), f"{st['label']} {ys[-1]:.1f}", fontsize=6.4, va="center")
ax.set_xticks(Ts)
ax.set_xlim(4, 27)
ax.set_xlabel("Number of tasks")
ax.set_ylabel("Final average accuracy (%)")
ax.set_title("Accuracy vs. sequence length", loc="left")
style_axes(ax)

ax = axes[1]
sel = [load(names["dualprompt"].format(T=T))["prompt_selection_acc"][-1] for T in Ts]
chance = [100 / T for T in Ts]
st = STYLE["dualprompt"]
ax.plot(Ts, sel, color=st["color"], marker=st["marker"], ms=4, mec="white", mew=0.6, label="DualPrompt: correct E-prompt")
ax.plot(Ts, chance, color="#5b6372", lw=1.0, ls=(0, (4, 2)), label="chance (1 / number of tasks)")
for T, v in zip(Ts, sel):
    ax.text(T, v + 1.5, f"{v:.1f}", fontsize=6.4, ha="center")
ax.set_xticks(Ts)
ax.set_xlim(4, 21)
ax.set_ylim(0, 45)
ax.set_xlabel("Number of tasks")
ax.set_ylabel("Correct E-prompt at test time (%)")
ax.set_title("DualPrompt prompt selection", loc="left")
ax.legend(frameon=False, loc="upper right")
style_axes(ax)
fig.tight_layout()
save(fig, "task_count")

# ------------------------------------------------ 3. accuracy matrices (CIFAR-100, 10 tasks)
mats = [("L2P", "cifar100_T10_l2p_seed0"), ("DualPrompt", "cifar100_T10_dualprompt_seed0"),
        ("CODA-Prompt (5 ep)", "cifar100_T10_coda_5ep_seed0")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
cmap = matplotlib.colormaps["Blues"]
for ax, (title, fname) in zip(axes, mats):
    A = load(fname)["acc_matrix"]
    T = len(A)
    R = np.full((T, T), np.nan)
    for t, row in enumerate(A):
        R[t, :len(row)] = row
    im = ax.imshow(R, vmin=50, vmax=100, cmap=cmap)
    for t in range(T):
        for i in range(t + 1):
            ax.text(i, t, f"{R[t, i]:.0f}", ha="center", va="center", fontsize=4.6,
                    color="white" if R[t, i] > 75 else "#191919")
    ax.set_xticks(range(T), range(1, T + 1))
    ax.set_yticks(range(T), range(1, T + 1))
    ax.tick_params(length=0, labelsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Evaluated on task")
axes[0].set_ylabel("After learning task")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("Accuracy (%)", fontsize=6.8)
cb.ax.tick_params(labelsize=6)
cb.outline.set_visible(False)
save(fig, "accuracy_matrices")
