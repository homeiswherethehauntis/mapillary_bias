#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from libpysal.weights import Queen, W
from esda import Moran, Moran_Rate

# Paths
ROOT = Path(__file__).resolve().parents[1]

SHP_PATH = ROOT / "data" / "LSOA_joined_remodeling_with_centroid.shp"
CSV_PATH = ROOT / "data" / "LSOA_revised.csv"
EDGES_PATH = ROOT / "data" / "queen_edges.csv"
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_DIR / "fig_2_B.pdf"
OUT_SVG = OUT_DIR / "fig_2_B.svg"

# Column names
COL_NUM = "IC"
COL_POP = "population"
COL_AREA = "area_km2"
COL_ROAD = "road_km"

# Style
plt.rcParams.update(
    {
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
        "legend.fontsize": 8,
        "figure.titlesize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
sns.set_style("white")

cm = 1 / 2.54
figsize = (18.3 * cm, 4.9 * cm)

# Load data in the original polygon order. Use total residents, not density, for IP.
df = pd.read_csv(CSV_PATH, float_precision="round_trip").set_index("LSOA21CD").sort_index()
if not df.index.is_unique:
    raise ValueError("Duplicate LSOA codes.")
if df[COL_NUM].isna().any() or not df[[COL_POP, COL_AREA, COL_ROAD]].gt(0).all().all():
    raise ValueError("Missing image count or invalid exposure.")

# Spatial weights. Each Queen pair is stored once. Keep the island with no neighbours.
if EDGES_PATH.exists():
    neighbours = {code: [] for code in df.index}
    for a, b in pd.read_csv(EDGES_PATH).itertuples(index=False, name=None):
        neighbours[a].append(b)
        neighbours[b].append(a)
    w = W(neighbours, id_order=df.index.tolist())
else:
    # Rebuilding the same weights requires the full, unsimplified LSOA polygons.
    gdf = gpd.read_file(SHP_PATH, columns=["LSOA21CD"]).set_index("LSOA21CD").loc[df.index]
    w = Queen.from_dataframe(gdf, use_index=False)
w.transform = "r"

# Statistics. Plot the same standardised count or adjusted rates used in the tests.
events = df[COL_NUM].to_numpy(dtype=float)
panels = [("IC", None), ("IP", COL_POP), ("IA", COL_AREA), ("IR", COL_ROAD)]
fig, axes = plt.subplots(1, len(panels), figsize=figsize, constrained_layout=True)

for ax, (name, denominator) in zip(axes, panels):
    np.random.seed(42)
    if denominator is None:
        stat = Moran(events, w, permutations=999)
    else:
        exposure = df[denominator].to_numpy(dtype=float)
        stat = Moran_Rate(events, exposure, w, adjusted=True, permutations=999)
    z = stat.z
    wz = w.sparse.dot(z)
    print(f"{name}: I={stat.I:.6f}, p={stat.p_sim:.3f}")

    # The line is the fitted spatial lag against the standardised observations.
    ax.scatter(z, wz, s=2.85, color="#ABDAF4", edgecolor="none", alpha=0.6, rasterized=True)
    slope = np.dot(z, wz) / np.dot(z, z)
    x = np.array([z.min(), z.max()])
    ax.plot(x, slope * x, color="#667CB8", linewidth=1.12)
    ax.axhline(0, linestyle="--", color="#666571", linewidth=0.59)
    ax.axvline(0, linestyle="--", color="#666571", linewidth=0.59)

    ax.set_title(f"{name}   I = {stat.I:.4f}   p = {stat.p_sim:.3f}", fontsize=7.8, fontweight="bold")
    ax.set_xlabel("Standardised count" if name == "IC" else "Standardised adjusted rate", fontsize=7.4)
    if name == "IC":
        ax.set_ylabel("Spatial lag", fontsize=7.4)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(width=0.5, length=2, direction="in", colors="black")

    for spine_name, spine in ax.spines.items():
        if spine_name in ["left", "bottom"]:
            spine.set_linewidth(0.5)
            spine.set_edgecolor("black")

# Save
fig.savefig(OUT_PDF, dpi=450, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_SVG, dpi=450, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

print(f"Saved: {OUT_PDF}")
print(f"Saved: {OUT_SVG}")
