#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import mapclassify
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle


# Paths
ROOT = Path(__file__).resolve().parents[1]

SHP_PATH = ROOT / "data" / "LSOA_joined_remodeling.shp"
BOUNDARY_PATH = ROOT / "data" / "Regions_December_2021_EN_BFC_2022_-2718764585271217414" / "regions_wales_england.geojson"
CSV_PATH = ROOT / "data" / "LSOA_revised.csv"

OUTDIR = ROOT / "outputs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUTDIR / "fig_2_A.pdf"
OUT_SVG = OUTDIR / "fig_2_A.svg"

# Settings (default Matplotlib font; no external fonts)
VARIABLES = [
    ("IC", "Images per LSOA"),
    ("IP", "Images per resident"),
    ("IA", "Images per km²"),
    ("IR", "Images per road km"),
]
CUSTOM_COLORS = ["#D7EACF", "#B9DFF3", "#87ADD0", "#898FBF"]
CMAP = ListedColormap(CUSTOM_COLORS)
BOUNDARY_COLOR = "#353538"
LONDON_BBOX = (495000, 156000, 565000, 205000)

# Load geometry only. The original polygon attributes predate image ID deduplication.
gdf = gpd.read_file(SHP_PATH, columns=["LSOA21CD"], encoding="ISO-8859-1").to_crs(epsg=27700)
gdf_boundary = gpd.read_file(BOUNDARY_PATH).to_crs(epsg=27700)
rates = pd.read_csv(CSV_PATH, float_precision="round_trip")
gdf = gdf.merge(rates[["LSOA21CD", "IC", "IP", "IA", "IR"]], on="LSOA21CD", how="left", validate="one_to_one")
if len(gdf) != len(rates) or gdf[["IC", "IP", "IA", "IR"]].isna().any().any():
    raise ValueError("Check LSOA codes and rates.")
# Simplification is for display only, never for constructing spatial weights.
gdf.geometry = gdf.geometry.simplify(50, preserve_topology=True)
gdf_boundary.geometry = gdf_boundary.geometry.simplify(50, preserve_topology=True)
x0, y0, x1, y1 = gdf.total_bounds
xmin, ymin, xmax, ymax = LONDON_BBOX
london = gdf.cx[xmin:xmax, ymin:ymax]

# Layout
fig, axes = plt.subplots(
    3,
    len(VARIABLES),
    figsize=(18.3 / 2.54, 9 / 2.54),
    gridspec_kw={"height_ratios": [1.0, 0.45, 0.24]},
)
fig.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.91,
    bottom=0.02,
    wspace=0.04,
    hspace=0.08,
)

# Plot
for i, (value_col, legend_title) in enumerate(VARIABLES):
    ax, axins, axleg = axes[0, i], axes[1, i], axes[2, i]
    axleg.axis("off")
    axleg.set_xlim(0, 1)
    axleg.set_ylim(0, 1)
    ax.set_title(f"{value_col}   {legend_title}", fontsize=8.75)

    # Use the same national quartile cut points for the full map and London.
    scheme = mapclassify.Quantiles(gdf[value_col], k=4)
    bins = scheme.bins.tolist()
    legend_labels = ["0.00–0.00"]
    for lo, hi in zip(bins[:-1], bins[1:]):
        if value_col == "IC":
            legend_labels.append(f"{lo + 1:,.0f}–{hi:,.0f}")
        else:
            digits = 3 if value_col == "IP" else 2
            lower = "0" if lo == 0 else f"{lo:,.{digits}f}"
            legend_labels.append(f">{lower}–{hi:,.{digits}f}")

    for frame, target in [(gdf, ax), (london, axins)]:
        classes = np.searchsorted(bins, frame[value_col], side="left")
        frame.plot(
            color=CMAP(classes),
            linewidth=0,
            edgecolor="none",
            antialiased=False,
            rasterized=True,
            ax=target,
        )
        gdf_boundary.boundary.plot(
            ax=target, linewidth=0.2 if target is ax else 0.34,
            color=BOUNDARY_COLOR, rasterized=True,
        )

    ax.set_xlim(x0 - 9000, x1 + 9000)
    ax.set_ylim(y0 - 9000, y1 + 9000)
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fc="none", ec="#434348", lw=0.46))
    ax.plot([516000, 616000], [18500, 18500], color="black", lw=0.75, marker="|", markersize=2)
    ax.text(566000, 23500, "100 km", ha="center", va="bottom", fontsize=6.5)
    ax.axis("off")

    axins.set_xlim(xmin, xmax)
    axins.set_ylim(ymin, ymax)
    axins.set_aspect("equal", adjustable="box")
    axins.set_xticks([])
    axins.set_yticks([])
    axins.set(xlabel="", ylabel="")
    axins.text(
        0.02,
        0.98,
        "London",
        transform=axins.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.3},
    )

    for k, (color, label) in enumerate(zip(CUSTOM_COLORS, legend_labels)):
        x, y = 0.01 + 0.405 * (k // 2), 0.73 - 0.50 * (k % 2)
        axleg.add_patch(Rectangle((x, y - 0.10), 0.055, 0.20, transform=axleg.transAxes, color=color))
        axleg.text(x + 0.068, y, label, ha="left", va="center", transform=axleg.transAxes, fontsize=6.3)

# Save
fig.savefig(OUT_PDF, dpi=450, bbox_inches="tight")
fig.savefig(OUT_SVG, dpi=450, bbox_inches="tight")
plt.show()
