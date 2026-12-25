#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Fig. S2: distribution of each pairwise SHAP interaction in probability units.

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt


# Paths

ROOT = Path(__file__).resolve().parents[1]

FILE_INTER_RAW = (
    ROOT / "outputs" / "SHAP_INTERACTION" / "IP"
    / "shap_inter_raw_low.npy"
)
FILE_SIGNED = FILE_INTER_RAW.with_name("shap_signed_mean_low.csv")

OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_DIR / "fig_7_A_right.pdf"
OUT_SVG = OUT_DIR / "fig_7_A_right.svg"


# Style

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",

    # Force all-black to avoid seaborn grey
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




feature_name_map = {
    "indicator_sex_female":                "FP",
    "indicator_Ethnic_nonwhite":           "NWP",
    "indicator_education_noqualification": "NQP",
    "indicator_age_elder":                 "EP",
    "indicator_age_children":              "CP",
    "indicator_NS-SeC_unemployed":         "UEP",
    "indicator_NS-SeC_students":           "SP",
}


# Load data

interaction_values = np.load(FILE_INTER_RAW)  # (n_samples, n_feat, n_feat)

df_signed = pd.read_csv(FILE_SIGNED, index_col=0)
cols_long = list(df_signed.columns)  # same order as the interaction tensor

short_names = [feature_name_map.get(c, c) for c in cols_long]
n_feat = interaction_values.shape[1]


if len(short_names) != n_feat:
    raise ValueError("Interaction matrix and feature names do not agree")
np.testing.assert_allclose(df_signed.values, interaction_values.mean(axis=0), atol=1e-12)


# Build long table

records = []
mean_abs = {}
for i in range(n_feat):
    for j in range(i + 1, n_feat):
        pair = f"{short_names[i]} × {short_names[j]}"
        vals = interaction_values[:, i, j]
        mean_abs[pair] = np.abs(vals).mean()
        records.extend([(pair, float(v)) for v in vals])

df_box = pd.DataFrame(records, columns=["Pair", "SHAP Interaction Value"])


pair_order = sorted(mean_abs, key=mean_abs.get, reverse=True)


# Plot

cm = 1 / 2.54
fig, ax = plt.subplots(figsize=(10 * cm, 11 * cm))

sns.boxplot(
    y="Pair",
    x="SHAP Interaction Value",
    data=df_box,
    order=pair_order,
    orient="h",
    showfliers=False,
    ax=ax,
    boxprops=dict(facecolor="none", edgecolor="black", linewidth=0.6),
    whiskerprops=dict(color="black", linewidth=0.6),
    medianprops=dict(color="black", linewidth=0.8),
    capprops=dict(color="black", linewidth=0.6),
)

# Reference line x=0
ax.axvline(0.0, color="red", linestyle="--", linewidth=1.0, zorder=0)

# Titles/labels
ax.set_title(
    "Distribution of SHAP Interactions Across Variable Pairs",
    fontsize=8, color="black", pad=4
)
ax.set_ylabel("")
ax.set_xlabel("SHAP interaction value", fontsize=8, color="black")
ax.set_axisbelow(True)
ax.grid(axis="y", linestyle=":", linewidth=0.45, color="#cccccc")

for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_color("black")

# Tick styling
ax.tick_params(axis="both", which="major", width=0.5, length=2, labelsize=8, colors="black")

# Spines: keep left/bottom only
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.spines["left"].set_linewidth(0.5)
ax.spines["bottom"].set_linewidth(0.5)
ax.spines["left"].set_edgecolor("black")
ax.spines["bottom"].set_edgecolor("black")

plt.tight_layout()


# Save

fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0)

plt.close(fig)
print("[DONE] Saved:", OUT_PDF)
print("[DONE] Saved:", OUT_SVG)
