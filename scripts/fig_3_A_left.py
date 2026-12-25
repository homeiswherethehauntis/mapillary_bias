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
CSV_PATH = DATA_DIR / "LSOA_revised.csv"
BOUNDARY_PATH = DATA_DIR / "Regions_December_2021_EN_BFC_2022_-2718764585271217414" / "regions_wales_england.geojson"

OUT_PDF = OUTDIR / "fig_3_A_left.pdf"
OUT_SVG = OUTDIR / "fig_3_A_left.svg"
OUT_TIF = OUTDIR / "fig_3_A_left.tiff"

# Settings
FIGSIZE = (6.1 / 2.54, 8.6 / 2.54)
LSOA_CODE_COL = "LSOA21CD"
CLASS_COL = "IP_class"
ID_COL = "IP_cluster"
FOCUS_IDS = [1, 2, 3, 5, 6, 9, 10, 11, 13, 14]
LABEL_OFFSETS = {13: (11, 9)}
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
main_ax = fig.add_axes([0.02, 0.19, 0.96, 0.67])
fig.suptitle("A.  Population (IP)", fontsize=10.9, fontweight="bold")
main_ax.set_title(f"{gdf[ID_COL].nunique()} significant clusters", fontsize=8.55)
gdf.plot(
    ax=main_ax, color=gdf[CLASS_COL].map(COLORS), edgecolor="none",
    linewidth=0, antialiased=False, rasterized=True,
)
gdf_region.boundary.plot(ax=main_ax, color=BOUNDARY_COLOR, linewidth=0.25, rasterized=True)
main_ax.set_xlim(xmin - 9000, xmax + 9000)
main_ax.set_ylim(ymin - 9000, ymax + 9000)
main_ax.set_aspect("equal")
main_ax.axis("off")

# Anchor each selected ID inside a member LSOA near the centre of the cluster.
for cid in FOCUS_IDS:
    members = gdf.loc[gdf[ID_COL].eq(cid), "geometry"]
    if members.empty:
        raise ValueError(f"Missing cluster {cid}")
    centre = members.centroid
    weights = members.area
    x = (centre.x * weights).sum() / weights.sum()
    y = (centre.y * weights).sum() / weights.sum()
    points = members.representative_point()
    anchor = points.loc[((points.x - x) ** 2 + (points.y - y) ** 2).idxmin()]
    offset = LABEL_OFFSETS.get(cid, (0, 0))
    main_ax.annotate(
        str(cid), (anchor.x, anchor.y), xytext=offset, textcoords="offset points",
        ha="center", va="center", fontsize=7.25, fontweight="bold",
        arrowprops={"arrowstyle": "-", "lw": 0.5} if offset != (0, 0) else None,
        path_effects=[pe.withStroke(linewidth=1.1, foreground="white")],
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
    fig.add_artist(mpatches.Rectangle((x - 0.04, 0.145), 0.08, 0.02, transform=fig.transFigure, fc=color))
    fig.text(x, 0.11, name.capitalize(), ha="center", va="center", fontsize=7.38)
    fig.text(x, 0.06, f"{counts.get(name, 0):,}", ha="center", va="center", fontsize=8.15)

# Save outputs
fig.savefig(OUT_PDF, dpi=450, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_SVG, dpi=450, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT_TIF, dpi=600, format="tiff")
plt.show()
