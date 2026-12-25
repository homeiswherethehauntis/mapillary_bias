#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Paths
ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "outputs" / "OCI" / "IR" / "OCI_results.csv"
OUTDIR = ROOT / "outputs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUTDIR / "fig_4_C.pdf"
OUT_SVG = OUTDIR / "fig_4_C.svg"

# Read data
df = pd.read_csv(CSV_PATH)

required = {"Group", "OCI"}
missing = required - set(df.columns)
if missing:
    raise KeyError(f"Missing required columns: {sorted(missing)}")

group_to_abbr = {
    "Sex Female": "FP",
    "Ethnic Nonwhite": "NWP",
    "Education Noqualification": "NQP",
    "Age Elder": "EP",
    "Age Children": "CP",
    "Ns Sec Unemployed": "UEP",
    "Ns Sec Students": "SP",
}

df = df.dropna(subset=["OCI"]).copy()
df["OCI"] = df["OCI"].astype(float)

df["GroupShort"] = df["Group"].map(group_to_abbr).fillna(df["Group"])
df = df.sort_values("OCI", ascending=False).reset_index(drop=True)

COL_HIGH = "#9294BB"
COL_LOW = "#7CC0A2"
df["Color"] = df["OCI"].apply(lambda x: COL_HIGH if x > 1 else COL_LOW)

# Plot
cm = 1 / 2.54
fig, ax = plt.subplots(figsize=(6 * cm, 9 * cm))

bars = ax.barh(
    y=df["GroupShort"],
    width=df["OCI"],
    color=df["Color"],
    height=0.6,
    edgecolor="none",
)

for bar, oci in zip(bars, df["OCI"].values):
    ax.text(
        bar.get_width() + 0.025,
        bar.get_y() + bar.get_height() / 2,
        f"{oci:.4f}" if 0 < abs(oci - 1) < 0.0005 else f"{oci:.3f}",
        va="center",
        ha="left",
        fontsize=8,
        color="black",
    )

# Reference line at OCI = 1.0
ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, zorder=0)

# Use the same scale in A, B and C.
ax.set_xlim(0, 1.5)
ax.set_xticks([0, 0.5, 1.0, 1.5], ["0", "0.5", "1.0", "1.5"])

ax.set_xlabel("OCI", fontsize=8, color="black")

ax.tick_params(axis="x", width=0.5, length=2, labelsize=8, colors="black")
ax.tick_params(axis="y", width=0.5, length=2, labelsize=8, colors="black")

for spine in ax.spines.values():
    spine.set_linewidth(0.5)
    spine.set_edgecolor("black")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.invert_yaxis()
ax.set_title("C. IR", loc="left", fontsize=10, fontweight="bold")

plt.tight_layout()

# Save
fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0)

plt.show()
print("Saved:", OUT_PDF)
print("Saved:", OUT_SVG)
