#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTDIR = ROOT / "outputs" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

SHP_PATH = DATA_DIR / "LSOA_joined_remodeling_noShapeArea.shp"
COL_TXT_PATH = DATA_DIR / "satscan_input_IA" / "IA.col.txt"
CSV_PATH = DATA_DIR / "LSOA_revised.csv"
BOUNDARY_PATH = DATA_DIR / "Regions_December_2021_EN_BFC_2022_-2718764585271217414" / "regions_wales_england.geojson"

OUT_PDF = OUTDIR / "fig_3_B_left.pdf"
OUT_SVG = OUTDIR / "fig_3_B_left.svg"
OUT_TIF = OUTDIR / "fig_3_B_left.tiff"

# Settings
FIGSIZE = (5.94 / 2.54, 12.85 / 2.54)
LSOA_CODE_COL = "LSOA21CD"
CLASS_COL = "IA_class"
ID_COL = "IA_cluster"
# Inset bounds (west, east, south, north) and label positions in BNG kilometres.
DETAIL = (320, 595, 219, 439)
CORNER = (193, 237, 48.6, 79.4)
LABEL_POSITIONS = {
    1: (375, 171), 2: (270, 275), 3: (494, 142), 4: (568, 318),
    6: (614, 231), 8: (271, 56), 9: (461, 457), 10: (266, 118),
    11: (497, 408), 21: (634, 271), 26: (167, 45), 27: (397, 358),
    30: (370, 329), 32: (390, 338),
}
BOUNDARY_COLOR = "#4D4D4D"
COLORS = {"low": "#BBD4CB", "unclassified": "#F4F4F4", "high": "#C1C2D2"}

# Read formal SaTScan membership. A polygon touching a scan circle need not be a member.
gdf = gpd.read_file(SHP_PATH, columns=[LSOA_CODE_COL]).to_crs(epsg=27700)
gdf_region = gpd.read_file(BOUNDARY_PATH).to_crs(epsg=27700)

if LSOA_CODE_COL not in gdf.columns:
    raise KeyError(f"Column '{LSOA_CODE_COL}' not found in {SHP_PATH.name}")

df = pd.read_csv(CSV_PATH, usecols=[LSOA_CODE_COL, CLASS_COL, ID_COL])
gdf = gdf.merge(df, on=LSOA_CODE_COL, how="left", validate="one_to_one")
if len(gdf) != len(df) or not gdf[CLASS_COL].isin(COLORS).all():
    raise ValueError("Check LSOA codes and cluster classes.")
if not gdf[ID_COL].isna().equals(gdf[CLASS_COL].eq("unclassified")):
    raise ValueError("Cluster IDs and membership disagree.")

# Simplify only for display.
gdf.geometry = gdf.geometry.simplify(50, preserve_topology=True)
gdf_region.geometry = gdf_region.geometry.simplify(50, preserve_topology=True)
xmin, ymin, xmax, ymax = gdf.total_bounds

# Main map
fig = plt.figure(figsize=FIGSIZE)
main_ax = fig.add_axes([0.02, 0.481, 0.96, 0.467])
fig.suptitle("B. IA", y=0.970, va="center", fontsize=10.9, fontweight="bold", fontfamily="Arial")
gdf.plot(
    ax=main_ax, color=gdf[CLASS_COL].map(COLORS), edgecolor="none",
    linewidth=0, antialiased=False, rasterized=True,
)
gdf_region.boundary.plot(ax=main_ax, color=BOUNDARY_COLOR, linewidth=0.25, rasterized=True)
main_ax.set_xlim(xmin - 9000, xmax + 9000)
main_ax.set_ylim(ymin - 9000, ymax + 9000)
main_ax.set_aspect("equal")
main_ax.axis("off")

# Show crowded areas at a larger scale without leader lines.
def draw_inset(parent, box, position, dashed=False):
    left, right, bottom, top = [v * 1000 for v in box]
    style = (0, (2.8, 2.3)) if dashed else "-"
    parent.add_patch(mpatches.Rectangle(
        (left, bottom), right - left, top - bottom, fill=False,
        edgecolor="#434349", linewidth=0.51, linestyle=style, zorder=8,
    ))
    ax = fig.add_axes(position)
    region = gdf.cx[left:right, bottom:top]
    region.plot(
        ax=ax, color=region[CLASS_COL].map(COLORS), edgecolor="none",
        linewidth=0, antialiased=False, rasterized=True,
    )
    gdf_region.boundary.plot(ax=ax, color=BOUNDARY_COLOR, linewidth=0.23, rasterized=True)
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set(xlabel="", ylabel="")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#434349")
        spine.set_linewidth(0.51)
        spine.set_linestyle(style)
    return ax


detail_ax = draw_inset(main_ax, DETAIL, [0.0595, 0.135, 0.881, 0.326])
corner_ax = draw_inset(main_ax, CORNER, [0.0595, 0.841, 0.295, 0.0955], dashed=True)

# Label each significant cluster once, using the same IDs as the RR table.
clusters = pd.read_csv(COL_TXT_PATH, sep=r"\s+", header=None, usecols=[0, 2, 3, 10])
clusters = clusters.loc[clusters[10] <= 0.05].set_index(0)
if not clusters.index.is_unique or set(clusters.index) != set(gdf[ID_COL].dropna()):
    raise ValueError("Check significant cluster IDs against formal membership.")

for cid, row in clusters.iterrows():
    east, north = row[2] / 1000, row[3] / 1000
    target = main_ax
    for (west, east_edge, south, north_edge), ax in [(DETAIL, detail_ax), (CORNER, corner_ax)]:
        if west < east < east_edge and south < north < north_edge:
            target = ax
    # Keep the label within the cluster when its scan centre is near an edge or another ID.
    x, y = LABEL_POSITIONS.get(cid, (east, north))
    target.text(
        x * 1000, y * 1000, str(cid), ha="center", va="center", zorder=60,
        fontsize=7.15 if target is main_ax else 6.6, fontweight="bold", fontfamily="Arial",
        color="#19181E", path_effects=[pe.withStroke(linewidth=1.4, foreground="#FFFFFFEF")],
    )

# Scale bar
scale_start, scale_end = 516000, 616000
scale_y = 18500
main_ax.plot([scale_start, scale_end], [scale_y, scale_y], color="black", lw=0.75, marker="|", markersize=2)
main_ax.text(
    (scale_start + scale_end) / 2,
    scale_y + 5000,
    "100 km",
    ha="center",
    va="bottom",
    fontsize=6.9,
    zorder=20,
)

# Legend
counts = gdf[CLASS_COL].value_counts()
for k, (name, color) in enumerate(COLORS.items()):
    x = (k + 0.5) / 3
    fig.add_artist(mpatches.Rectangle((x - 0.04, 0.096), 0.08, 0.0145, transform=fig.transFigure, fc=color))
    fig.text(x, 0.076, name.capitalize(), ha="center", va="center", fontsize=7.38)
    fig.text(x, 0.042, f"{counts.get(name, 0):,}", ha="center", va="center", fontsize=8.15)

# Save outputs
fig.savefig(OUT_PDF, dpi=450, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_SVG, dpi=450, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_TIF, dpi=600, format="tiff")
plt.show()
