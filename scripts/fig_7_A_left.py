#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# Paths

ROOT = Path(__file__).resolve().parents[1]

FILE_SIGNED = (
    ROOT
    / "outputs" / "SHAP_INTERACTION" / "IP"
    / "shap_signed_mean_low.csv"
)
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_DIR / "fig_7_A_left.pdf"
OUT_SVG = OUT_DIR / "fig_7_A_left.svg"


# Style

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",

    # Force all-black to avoid grey
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


sns.set_style("white")


# Short names & order

feature_name_map = {
    "indicator_sex_female":                "FP",
    "indicator_Ethnic_nonwhite":           "NWP",
    "indicator_education_noqualification": "NQP",
    "indicator_age_elder":                 "EP",
    "indicator_age_children":              "CP",
    "indicator_NS-SeC_unemployed":         "UEP",
    "indicator_NS-SeC_students":           "SP",
}
short_order = ["FP", "NWP", "NQP", "EP", "CP", "UEP", "SP"]


# Read matrix + rename + enforce order

df_total = pd.read_csv(FILE_SIGNED, index_col=0)

# Your CSV may already use long names; robust rename both axes
df_total.rename(index=feature_name_map, columns=feature_name_map, inplace=True)

missing = [k for k in short_order if (k not in df_total.index or k not in df_total.columns)]
if missing:
    raise KeyError(
        f"Missing keys after renaming: {missing}. "
        "Please check the CSV row/column names and feature_name_map."
    )

# A displayed value of 1 corresponds to a probability contribution of 0.001.
df_total = 1000 * df_total.loc[short_order, short_order].astype(float)
limit = 15.0  # common symmetric scale for IP, IA and IR
labels = df_total.map(lambda v: f"{v:.4f}" if abs(v) < 0.005 else f"{v:.2f}")

# Mask upper triangle + diagonal
mask = np.triu(np.ones_like(df_total, dtype=bool), k=0)



# Custom colormap

custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom_shap_cmap",
    [(0.0, "#7cc0a2"), (0.5, "#FFFFFF"), (1.0, "#9294bb")],
    N=256
)


# Plot

cm = 1 / 2.54
fig, ax = plt.subplots(figsize=(8 * cm, 8 * cm))

hm = sns.heatmap(
    df_total,
    annot=labels,
    fmt="",
    annot_kws={"fontsize": 6.5},
    vmin=-limit,
    vmax=limit,
    cmap=custom_cmap,
    center=0,
    square=True,
    linewidths=0,
    mask=mask,
    cbar_kws={
        "label": "Mean signed SHAP interaction (×0.001)",
        "shrink": 0.85,
        "aspect": 40,          
        "orientation": "horizontal",
        "pad": 0.15
    },
    ax=ax
)



for t in ax.texts:
    t.set_color("black")

# Axis tick labels
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", color="black")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color="black")

# Title
ax.set_title("Mean signed SHAP interaction", fontsize=8, color="black", pad=4)

# Axes spines
for s in ax.spines.values():
    s.set_linewidth(0.5)
    s.set_edgecolor("black")

# Colorbar styling
cbar = ax.collections[0].colorbar
cbar.ax.xaxis.label.set_color("black")
for lbl in cbar.ax.get_xticklabels():
    lbl.set_color("black")
cbar.ax.tick_params(width=0.5, length=2, colors="black")

for s in cbar.ax.spines.values():
    s.set_linewidth(0.5)
    s.set_edgecolor("black")



n = len(short_order)
for i in range(n):
    ax.plot([i, i + 1], [i, i + 1], color="black", lw=0.7, linestyle="--", zorder=10)

plt.tight_layout()


#  Save

fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0)

plt.close(fig)
print("[DONE] Saved:", OUT_PDF)
print("[DONE] Saved:", OUT_SVG)
