"""Pipeline figure for the APAI paper (CVPR template, full text width)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 6.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

# palette
INK = "#1f2430"
MUTED = "#5b6372"
FROZEN_FC, FROZEN_EC = "#e7ebf2", "#7d8aa3"
TRAIN_FC, TRAIN_EC = "#fde3c8", "#d9822b"
TRAIN_STRONG = "#f2a65a"
PANEL_EC = "#c4cad6"
PATCH = "#f3f4f7"

W, H = 100, 64
fig = plt.figure(figsize=(7.0, 7.0 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


def box(x, y, w, h, text="", kind="frozen", fs=6.6, weight="normal", r=0.8, lw=0.8, ls="-", color=INK):
    fc, ec = {"frozen": (FROZEN_FC, FROZEN_EC), "train": (TRAIN_FC, TRAIN_EC),
              "plain": ("white", PANEL_EC), "none": ("none", PANEL_EC)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                weight=weight, color=color, zorder=3, linespacing=1.25)


def arrow(p, q, color=INK, lw=0.8, ls="-", rad=0.0, ms=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 ls=ls, shrinkA=0, shrinkB=0, zorder=4,
                                 connectionstyle=f"arc3,rad={rad}"))


def label(x, y, s, fs=6.6, ha="center", va="center", color=INK, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=5, **kw)


# ----------------------------------------------------------------- top: shared pipeline
TOP_Y0 = 39.5
ax.add_patch(FancyBboxPatch((0.6, TOP_Y0), 98.8, 23.9, boxstyle="round,pad=0,rounding_size=1.2",
                            fc="none", ec=PANEL_EC, lw=0.7, zorder=1))
label(1.8, 62.2, "Shared pipeline (class-incremental, no rehearsal buffer, no task ID at test time)",
      fs=6.8, ha="left", weight="bold")

# task stream
label(7.5, 58.6, "Task stream", fs=6.4, color=MUTED)
for i, t in enumerate([r"$\mathcal{T}_1$", r"$\mathcal{T}_2$", r"$\cdots$", r"$\mathcal{T}_t$"]):
    x = 2.0 + i * 2.9
    ax.add_patch(Rectangle((x, 53.6), 2.4, 3.4, fc="white" if t != r"$\cdots$" else "none",
                           ec=PANEL_EC if t != r"$\cdots$" else "none", lw=0.6, zorder=2))
    label(x + 1.2, 55.3, t, fs=6.4)
arrow((2.0, 52.6), (13.6, 52.6), color=MUTED, lw=0.6, ms=5)
label(7.8, 51.4, "time", fs=5.6, color=MUTED)

# image node
ax.add_patch(Rectangle((15.6, 48.4), 5.0, 5.0, fc=PATCH, ec=FROZEN_EC, lw=0.7, zorder=2))
for k in range(1, 4):  # patch grid
    ax.plot([15.6 + k * 1.25, 15.6 + k * 1.25], [48.4, 53.4], color=PANEL_EC, lw=0.35, zorder=3)
    ax.plot([15.6, 20.6], [48.4 + k * 1.25, 48.4 + k * 1.25], color=PANEL_EC, lw=0.35, zorder=3)
label(18.1, 46.9, r"image $x$", fs=6.4)
arrow((13.9, 55.3), (15.4, 51.6), color=MUTED, lw=0.6, ms=5)

# query ViT (upper lane)
box(25.0, 53.6, 15.5, 7.0, "ViT-B/16\nquery pass", kind="frozen", weight="bold")
label(32.75, 52.6, "", fs=5)
arrow((20.8, 52.4), (24.8, 56.2))

# prompt module
box(46.5, 53.6, 17.5, 7.0, "Prompt module\n" + r"$p = g_\phi\,(q(x))$", kind="train", weight="bold")
arrow((40.7, 57.1), (46.3, 57.1))
label(43.5, 58.6, r"$q(x)$", fs=6.4)
label(43.5, 55.7, "[CLS]", fs=5.4, color=MUTED)

# prompted ViT (lower lane)
box(34.0, 41.2, 32.0, 7.6, "", kind="frozen")
label(50.0, 46.8, "ViT-B/16  prompted pass", fs=6.6, weight="bold")
label(50.0, 44.3, "L2P: prompt tokens added to the input sequence", fs=5.3, color=MUTED)
label(50.0, 42.6, "DualPrompt, CODA-Prompt: prefixes on keys and values", fs=5.3, color=MUTED)
arrow((20.8, 49.4), (33.8, 45.0))
arrow((55.25, 53.4), (55.25, 49.0))
label(56.2, 51.2, r"$p$", fs=6.4, ha="left")

# head
box(70.0, 41.2, 8.6, 7.6, "Linear\nhead", kind="train", weight="bold")
arrow((66.2, 45.0), (69.8, 45.0))
label(68.0, 46.4, r"$f$", fs=6.4)

# output box
box(81.6, 41.2, 17.0, 19.4, "", kind="plain")
arrow((78.8, 45.0), (81.4, 45.0))
label(83.0, 58.7, "Training (task $t$)", fs=6.4, ha="left", weight="bold")
label(83.0, 55.4, "cross-entropy over the\nclasses of task $t$ only\n(earlier classes masked)", fs=5.7, ha="left", va="center", linespacing=1.3)
label(83.0, 51.6, r"$+\;\lambda\,\mathcal{L}_{\mathrm{match}}$ (L2P, DualPrompt)", fs=5.0, ha="left")
ax.plot([82.6, 97.6], [49.6, 49.6], color=PANEL_EC, lw=0.5, zorder=3)
label(83.0, 48.0, "Test", fs=6.4, ha="left", weight="bold")
label(83.0, 44.4, "arg max over all classes\nseen so far, task identity\nnot given", fs=5.7, ha="left", va="center", linespacing=1.3)

# legend
lx, ly = 2.0, 41.6
ax.add_patch(Rectangle((lx, ly + 2.8), 2.4, 1.6, fc=FROZEN_FC, ec=FROZEN_EC, lw=0.6, zorder=2))
label(lx + 3.1, ly + 3.6, "frozen (pre-trained)", fs=5.8, ha="left")
ax.add_patch(Rectangle((lx, ly + 0.2), 2.4, 1.6, fc=TRAIN_FC, ec=TRAIN_EC, lw=0.6, zorder=2))
label(lx + 3.1, ly + 1.0, "trainable", fs=5.8, ha="left")

# ----------------------------------------------------------------- bottom: three panels
PY0, PH = 0.6, 37.6
panels = [(0.6, 32.4), (33.8, 32.4), (67.0, 32.4)]
titles = ["(a) L2P  [CVPR 2022]", "(b) DualPrompt  [ECCV 2022]", "(c) CODA-Prompt  [CVPR 2023]"]
for (x0, w), t in zip(panels, titles):
    ax.add_patch(FancyBboxPatch((x0, PY0), w, PH, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="none", ec=PANEL_EC, lw=0.7, zorder=1))
    label(x0 + 1.2, PY0 + PH - 1.8, t, fs=6.8, ha="left", weight="bold")

# --- (a) L2P
x0 = 0.6
label(x0 + 1.2, 33.2, r"Prompt pool of $M$ key–prompt pairs", fs=6.0, ha="left", color=MUTED)
sel = {1, 3, 4}
for i in range(7):
    cx = x0 + 3.0 + i * 3.5
    if i == 5:
        label(cx + 0.9, 27.5, r"$\cdots$", fs=7)
        continue
    on = i in sel
    ax.add_patch(Circle((cx + 0.9, 30.0), 0.85, fc=TRAIN_STRONG if on else TRAIN_FC, ec=TRAIN_EC, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((cx, 24.6), 1.8, 3.6, fc=TRAIN_STRONG if on else TRAIN_FC, ec=TRAIN_EC, lw=0.6, zorder=2))
    lab = "M" if i == 6 else str(i + 1)
    label(cx + 0.9, 30.0, rf"$k_{{{lab}}}$", fs=4.8)
    label(cx + 0.9, 26.4, rf"$P_{{{lab}}}$", fs=4.8)
label(x0 + 16.2, 22.6, r"top-$N$ keys by $\cos(q(x), k_i)$  (selected: dark)", fs=5.8)
arrow((x0 + 16.2, 21.6), (x0 + 16.2, 19.4), ms=5)

# token strip
label(x0 + 1.2, 17.6, "Prompt tuning: inserted after [CLS]", fs=6.0, ha="left", color=MUTED)
toks = [("C", FROZEN_FC, FROZEN_EC)] + [("", TRAIN_STRONG, TRAIN_EC)] * 5 + [("", PATCH, FROZEN_EC)] * 7
for j, (s, fc, ec) in enumerate(toks):
    tx = x0 + 2.0 + j * 2.2
    ax.add_patch(Rectangle((tx, 13.2), 1.8, 2.6, fc=fc, ec=ec, lw=0.5, zorder=2))
    if s:
        label(tx + 0.9, 14.5, s, fs=4.8)
label(x0 + 2.9, 11.9, "[CLS]", fs=5.0, color=MUTED)
label(x0 + 10.6, 11.9, r"$N$ selected prompts", fs=5.0, color=MUTED)
label(x0 + 23.2, 11.9, "patch tokens", fs=5.0, color=MUTED)
label(x0 + 16.2, 8.0, r"$\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda \sum_{i\in \mathrm{sel}} \left(1-\cos(q(x),k_i)\right)$",
      fs=6.2)
label(x0 + 16.2, 4.4, "feature $f$: mean of outputs at prompt positions\none pool shared by all tasks", fs=5.6,
      color=MUTED, linespacing=1.3)

# --- (b) DualPrompt
x0 = 33.8
label(x0 + 1.2, 33.2, "Frozen ViT blocks", fs=6.0, ha="left", color=MUTED)
blk_y = [29.6, 27.0, 24.4, 21.8, 19.2]
for k, by in enumerate(blk_y):
    ax.add_patch(Rectangle((x0 + 2.0, by), 10.0, 2.0, fc=FROZEN_FC, ec=FROZEN_EC, lw=0.5, zorder=2))
    label(x0 + 7.0, by + 1.0, f"block {k + 1}", fs=5.2)
label(x0 + 7.0, 17.6, r"$\vdots$  blocks 6–12", fs=5.2, color=MUTED)

# G prompt
box(x0 + 17.0, 27.2, 13.6, 4.2, "G-prompt\nshared by all tasks", kind="train", fs=5.6, r=0.5, lw=0.6)
arrow((x0 + 16.8, 29.3), (x0 + 12.2, 29.3), ms=5)
arrow((x0 + 16.8, 28.4), (x0 + 12.2, 27.6), ms=5)

# E prompts
for i, s in enumerate(["1", "2", "", "T"]):
    ex = x0 + 17.0 + i * 3.5
    if s == "":
        label(ex + 1.2, 21.5, r"$\cdots$", fs=7)
        continue
    on = s == "2"
    ax.add_patch(Circle((ex + 1.2, 24.2), 0.8, fc=TRAIN_STRONG if on else TRAIN_FC, ec=TRAIN_EC, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((ex + 0.2, 19.6), 2.0, 3.6, fc=TRAIN_STRONG if on else TRAIN_FC, ec=TRAIN_EC, lw=0.6, zorder=2))
    label(ex + 1.2, 24.2, rf"$k_{s}$", fs=4.8)
    label(ex + 1.2, 21.4, rf"$e_{s}$", fs=4.8)
label(x0 + 23.3, 17.9, "E-prompts, one per task", fs=5.2, color=MUTED)
arrow((x0 + 16.8, 21.4), (x0 + 12.2, 23.4), ms=5)
arrow((x0 + 16.8, 21.0), (x0 + 12.2, 20.2), ms=5)

label(x0 + 16.2, 15.4, r"train: E-prompt $e_t$ of the current task", fs=5.6)
label(x0 + 16.2, 13.2, r"test: $e_{\hat t}$ with $\hat t=\mathrm{arg\,max}_{\tau}\,\cos(q(x),k_\tau)$", fs=5.6)
label(x0 + 16.2, 10.6, r"prefix tuning:  $\mathrm{MSA}\left(h_Q,\,[p_K;h_K],\,[p_V;h_V]\right)$", fs=6.0)
label(x0 + 16.2, 7.6, r"$\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + \lambda\left(1-\cos(q(x),k_t)\right)$", fs=6.2)
label(x0 + 16.2, 4.4, "feature $f$: [CLS] output\nwrong key at test time = wrong E-prompt", fs=5.6,
      color=MUTED, linespacing=1.3)

# --- (c) CODA-Prompt
x0 = 67.0
label(x0 + 1.2, 33.2, r"$M$ components, each a triple $(A_m, K_m, P_m)$", fs=6.0, ha="left", color=MUTED)
groups = [("task 1", "old"), ("task 2", "old"), ("…", "gap"), ("task $t$", "cur"), ("future", "fut")]
gx = x0 + 2.0
for name, state in groups:
    if state == "gap":
        label(gx + 1.4, 27.0, r"$\cdots$", fs=7)
        gx += 3.0
        continue
    for c in range(2):
        cx = gx + c * 2.6
        for r, sym in enumerate(["A", "K", "P"]):
            ry = 29.4 - r * 2.6
            if state == "old":
                fc, ec, ls = FROZEN_FC, FROZEN_EC, "-"
            elif state == "cur":
                fc, ec, ls = TRAIN_STRONG, TRAIN_EC, "-"
            else:
                fc, ec, ls = "white", PANEL_EC, (0, (2, 1.5))
            ax.add_patch(Rectangle((cx, ry), 2.1, 2.1, fc=fc, ec=ec, lw=0.5, ls=ls, zorder=2))
            if state != "fut":
                label(cx + 1.05, ry + 1.05, sym, fs=4.6)
    label(gx + 2.35, 23.0, name, fs=5.2, color=MUTED)
    gx += 6.2
label(x0 + 16.2, 19.9, "grey: earlier tasks, frozen     orange: task $t$, trained\nnew ones start orthogonal to old;  dashed: unused",
      fs=5.0, color=MUTED, linespacing=1.35)

label(x0 + 16.2, 16.2, r"$\alpha_m = \cos\left(q(x)\odot A_m,\;K_m\right)$", fs=6.4)
label(x0 + 16.2, 13.4, r"$p = \sum_{m} \alpha_m P_m$   (all components learned so far)", fs=6.4)
label(x0 + 16.2, 10.4, "prefix tuning in blocks 1–5, no hard selection", fs=5.8, color=MUTED)
label(x0 + 16.2, 7.4, r"$\mathcal{L} = \mathcal{L}_{\mathrm{CE}}$   (end-to-end, no matching loss)", fs=6.2)
label(x0 + 16.2, 4.0, "feature $f$: [CLS] output\nfixed pool shared out among the tasks", fs=5.6,
      color=MUTED, linespacing=1.3)

for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"pipeline.{ext}", dpi=400 if ext == "png" else None)
print("saved to", OUT)
