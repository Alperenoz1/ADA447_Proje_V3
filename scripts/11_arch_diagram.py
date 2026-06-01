#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_arch_diagram.py - Clean architecture flow diagram (PNG) for the article.

Produces results/figures/architecture.png — a horizontal, labeled flow:
  Input -> Projection -> LSTM -> Attention -> Concat -> Classifier -> Direction
with an adversarial callout under fea_con (Adv-ALSTM only).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "figures", "architecture.png")

# palette
INK="#1A2A44"; MUTED="#5A6B82"; TEAL="#1C7293"
LSTM="#0074D9"; ALSTM="#2ECC40"; ADV="#FF851B"; PURP="#7D4CE0"; BORDER="#CBD6E2"

stages = [
    ("Input",        "[5 × 11]",        "5-day window\nof 11 features",   LSTM),
    ("Input\nProjection", "Linear 11→11\n+ tanh", "W_proj [11×11]",   TEAL),
    ("LSTM",         "unit = 4",             "5 hidden states\n[5 × 4]",   LSTM),
    ("Attention",    "softmax α\nover 5 days", "context a_con [4]",        ALSTM),
    ("Concat",       "fea_con =\n[h_T ⊕ a_con]", "[8]",                    PURP),
    ("Classifier",   "Linear 8→1",      "logit",                          TEAL),
    ("Direction",    "sign()",               "▲ UP / ▼ DOWN",         ADV),
]

n = len(stages)
fig, ax = plt.subplots(figsize=(16, 5.2), dpi=160)
ax.set_xlim(0, 16); ax.set_ylim(0, 5.2); ax.axis("off")

bw, bh = 1.84, 1.55
gap = (16 - 0.6 - n*bw) / (n - 1)
x0 = 0.3
yc = 2.95
ytop = yc + bh/2

# title
ax.text(8, 4.92, "Adv-ALSTM Architecture — End-to-End Data Flow",
        ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
ax.text(8, 4.55, "(ALSTM / Adv-ALSTM path; Vanilla LSTM skips Attention & Concat)",
        ha="center", va="center", fontsize=11, color=MUTED, style="italic")

centers = []
for i, (title, sub, dim, color) in enumerate(stages):
    x = x0 + i*(bw+gap)
    cx = x + bw/2
    centers.append((x, cx))
    # card
    box = FancyBboxPatch((x, yc-bh/2), bw, bh,
                         boxstyle="round,pad=0.015,rounding_size=0.12",
                         linewidth=1.2, edgecolor=BORDER, facecolor="white", zorder=2)
    ax.add_patch(box)
    # top accent bar
    ax.add_patch(FancyBboxPatch((x+0.04, ytop-0.14), bw-0.08, 0.13,
                 boxstyle="round,pad=0.0,rounding_size=0.04",
                 linewidth=0, facecolor=color, zorder=3))
    ax.text(cx, yc+0.42, title, ha="center", va="center", fontsize=12.5,
            fontweight="bold", color=INK, zorder=4)
    ax.text(cx, yc-0.02, sub, ha="center", va="center", fontsize=10,
            color=color, family="monospace", zorder=4)
    ax.text(cx, yc-0.52, dim, ha="center", va="center", fontsize=8.8,
            color=MUTED, zorder=4)
    # arrow to next
    if i < n-1:
        xn = x0 + (i+1)*(bw+gap)
        ax.add_patch(FancyArrowPatch((x+bw, yc), (xn, yc),
                     arrowstyle="-|>", mutation_scale=15, lw=1.6,
                     color="#7B8794", zorder=1))

# adversarial callout under Concat (index 4)
cx_concat = centers[4][1]
ax.add_patch(FancyBboxPatch((cx_concat-1.7, 0.55, ), 3.4, 1.0,
             boxstyle="round,pad=0.02,rounding_size=0.08",
             linewidth=1.5, edgecolor=ADV, facecolor="#FFF3EA",
             linestyle=(0,(5,3)), zorder=2))
ax.text(cx_concat, 1.28, "⚠  Adversarial (Adv-ALSTM only)",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=ADV, zorder=4)
ax.text(cx_concat, 0.92, "fea_con + ε·δ   (ε=0.05, worst-case direction)",
        ha="center", va="center", fontsize=9.3, color="#8A5A00", family="monospace", zorder=4)
ax.text(cx_concat, 0.66, "→ fed to the SAME classifier",
        ha="center", va="center", fontsize=9.0, color="#8A5A00", style="italic", zorder=4)
# dashed connector from Concat down to callout
ax.add_patch(FancyArrowPatch((cx_concat, yc-bh/2), (cx_concat, 1.58),
             arrowstyle="-|>", mutation_scale=13, lw=1.4,
             color=ADV, linestyle=(0,(4,3)), zorder=1))

plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved:", os.path.abspath(OUT))
