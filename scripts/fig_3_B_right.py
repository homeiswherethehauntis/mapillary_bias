#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTDIR = ROOT / "outputs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

COL_TXT_PATH = DATA_DIR / "satscan_input_IA" / "IA.col.txt"

OUT_PDF = OUTDIR / "fig_3_B_right.pdf"
OUT_SVG = OUTDIR / "fig_3_B_right.svg"

# Read significant clusters from the SaTScan 10.3.1 spatial Poisson output.
df_cluster = pd.read_csv(COL_TXT_PATH, sep=r"\s+", header=None, usecols=[0, 10, 14])
df_cluster.columns = ["ClusterID", "p", "RelativeRisk"]
df_cluster = df_cluster.loc[df_cluster["p"] <= 0.05].copy()
if df_cluster.empty:
    raise ValueError(f"No significant clusters in {COL_TXT_PATH.name}")

# Build table data (High / Low)
df_cluster["ID"] = df_cluster["ClusterID"].astype(int)
df_cluster["RR"] = df_cluster["RelativeRisk"].map(lambda x: f"{x:.3f}" if x < 0.1 else f"{x:.2f}")

table_data = df_cluster[["ID", "RR"]].copy()
table_high = table_data[df_cluster["RelativeRisk"] > 1].reset_index(drop=True)
table_low = table_data[df_cluster["RelativeRisk"] < 1].reset_index(drop=True)

titles = [f"Low ({len(table_low)})", f"High ({len(table_high)})"]
max_rows = max(19, len(table_high), len(table_low))

def pad_table(df: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    missing = n_rows - len(df)
    if missing <= 0:
        return df
    padding = pd.DataFrame([[""] * df.shape[1]] * missing, columns=df.columns)
    return pd.concat([df, padding], ignore_index=True)

table_high = pad_table(table_high, max_rows)
table_low = pad_table(table_low, max_rows)

# Plot two tables side-by-side
fig, axes = plt.subplots(1, 2, figsize=(6.1 / 2.54, 8.5 / 2.54))

tables = [table_low, table_high]

for ax, df, title in zip(axes, tables, titles):
    ax.axis("off")

    tbl = ax.table(
        cellText=df.values.tolist(),
        colLabels=df.columns.tolist(),
        loc="center",
        cellLoc="center",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.55)
    tbl.scale(1.1, 1.5)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_linewidth(0)
        if row == 0:
            cell.set_facecolor("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F0F2F4" if row % 2 == 1 and df.iloc[row - 1, 0] != "" else "white")

    n_rows = len(df)
    ax.plot([0, 1], [1, 1], color="black", linewidth=0.6, transform=ax.transAxes)
    ax.plot(
        [0, 1],
        [1 - 1 / (n_rows + 1), 1 - 1 / (n_rows + 1)],
        color="black",
        linewidth=0.6,
        transform=ax.transAxes,
    )
    ax.plot([0, 1], [0, 0], color="black", linewidth=0.6, transform=ax.transAxes)

    ax.set_title(title, fontsize=8.15, fontweight="bold", pad=8)

plt.tight_layout()

# Save
fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0)

plt.show()
