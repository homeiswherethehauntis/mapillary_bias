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
COL_TXT_PATH = DATA_DIR / "satscan_input_IR" / "IR.col.txt"
CSV_PATH = DATA_DIR / "LSOA_revised.csv"
BOUNDARY_PATH = DATA_DIR / "Regions_December_2021_EN_BFC_2022_-2718764585271217414" / "regions_wales_england.geojson"

OUT_PDF = OUTDIR / "fig_3_C_left.pdf"
OUT_SVG = OUTDIR / "fig_3_C_left.svg"
OUT_TIF = OUTDIR / "fig_3_C_left.tiff"

# Settings
FIGSIZE = (5.94 / 2.54, 12.85 / 2.54)
LSOA_CODE_COL = "LSOA21CD"
CLASS_COL = "IR_class"
ID_COL = "IR_cluster"
# Inset bounds (west, east, south, north) and label positions in BNG kilometres.
DETAIL = (337, 607, 153, 369)
CORNER = (402, 438, 275, 300.2)
LABEL_POSITIONS = {
    2: (625.7, 232.1), 3: (402, 395), 4: (587, 311), 5: (452, 84),
    6: (283, 302), 9: (534, 130), 10: (271, 57), 11: (403, 611),
    13: (592, 193), 16: (632.7, 148.1), 18: (184, 53), 23: (426, 265),
    24: (465, 331), 25: (523.5, 172.5), 26: (512, 293), 27: (401, 265),
    28: (499, 308), 29: (504.5, 181.1), 31: (411, 281), 32: (420.9, 290.1),
    34: (405, 312), 35: (413.1, 286.5), 36: (423.1, 311.5), 37: (505.7, 168.1),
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
fig.suptitle("C. IR", y=0.970, va="center", fontsize=10.9, fontweight="bold", fontfamily="Arial")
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
corner_ax = draw_inset(detail_ax, CORNER, [0.0595, 0.841, 0.295, 0.0955], dashed=True)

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
