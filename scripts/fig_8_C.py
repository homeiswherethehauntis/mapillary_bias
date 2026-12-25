#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Requirements (same as just now):
# - NO proprietary font (use default font)
# - Force all-black text/axes (avoid grey)
# - Repo-friendly paths (relative)
# - Export PDF + SVG
# - Keep your original colours + TwoSlopeNorm centered at 0
# - Keep per-panel symmetric colour limits (±max|slope|)
# - Keep north arrow + scalebar styling

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from fig_S3 import regional_outlines, slope_cmap


#  Paths & parameters

ROOT = Path(__file__).resolve().parents[1]

BOUNDARY_PATH = (
    ROOT / "data"
    / "Regions_December_2021_EN_BFC_2022_-2718764585271217414"
    / "regions_wales_england.geojson"
)

DATA_BASE = ROOT / "outputs" / "ICE" / "IR" / "ICE_manual_output"
OUT_DIR = ROOT / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

label = "low"  # or "high"


# Style

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",

    # force all-black
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",

    # sizes
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# Colormap

custom_colors = ["#7CC0A2", "#DAEBD0", "white", "#D5EDF9", "#9294BB"]
cmap_cont = LinearSegmentedColormap.from_list("custom_sym", custom_colors, N=256)
cmap_cont = slope_cmap(cmap_cont, alpha=0.95)


# Features & labels

feature_cols = [
    "indicator_sex_female",
    "indicator_Ethnic_nonwhite",
    "indicator_education_noqualification",
    "indicator_age_elder",
    "indicator_age_children",
    "indicator_NS-SeC_unemployed",
    "indicator_NS-SeC_students",
]
rename_dict = {
    "indicator_sex_female": "FP",
    "indicator_Ethnic_nonwhite": "NWP",
    "indicator_education_noqualification": "NQP",
    "indicator_age_elder": "EP",
    "indicator_age_children": "CP",
    "indicator_NS-SeC_unemployed": "UEP",
    "indicator_NS-SeC_students": "SP",
}


# Basemap

region = regional_outlines(BOUNDARY_PATH)


# North arrow + scalebar

def draw_north_arrow_and_scalebar(ax):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()


    cx = x0 + (x1 - x0) * 0.13
    cy = y0 + (y1 - y0) * 0.74
    ax.fill([cx - 16000, cx, cx + 16000, cx],
            [cy, cy + 65000, cy, cy + 12000], color="black")
    ax.text(cx, cy + 75000, "N", ha="center", va="bottom", fontsize=8)

    scale_start = x0 + 230000
    scale_end = scale_start + 100000
    scale_y = cy + 5000
    ax.plot([scale_start, scale_end], [scale_y, scale_y], color="black", lw=0.8)
    for x in (scale_start, scale_end):
        ax.plot([x, x], [scale_y, scale_y + 14000], color="black", lw=0.8)
    ax.text(
        (scale_start + scale_end) / 2,
        scale_y + 16000,
        "100 km",
        ha="center",
        va="bottom",
        fontsize=8,
        color="black",
        zorder=11,
    )


# Layout

fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(19 / 2.54, 8 / 2.54))
axes = axes.flatten()
plt.subplots_adjust(wspace=0.45, hspace=0.28)
axes[0].axis("off")
axes[0].set_xlim(0, 582000)
axes[0].set_ylim(0, 660000)
axes[0].set_aspect("equal")
axes[0].set_title("C. IR", loc="left", weight="bold")
draw_north_arrow_and_scalebar(axes[0])


# Main loop

for i, feature in enumerate(feature_cols):
    ax = axes[i + 1]

    p = DATA_BASE / label / feature / f"slopes_{feature}_{label}.csv"
    short = rename_dict.get(feature, feature)

    if not p.exists():
        raise FileNotFoundError(f"Run ICE_IR.py first: {p}")

    df = pd.read_csv(p)


    gdf_pts = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["BNG_E"], df["BNG_N"]),
        crs="EPSG:27700",
    )


    m = float(np.nanmax(np.abs(gdf_pts["slope"].to_numpy(dtype=float))))
    if (not np.isfinite(m)) or (m == 0):
        vmin, vmax = -1e-9, 1e-9
    else:
        vmin, vmax = -m, m
    norm = mpl_colors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)


    gdf_pts.plot(
        ax=ax,
        column="slope",
        cmap=cmap_cont,
        norm=norm,
        markersize=1.69**2,
        linewidth=0,
        legend=False,
        zorder=2,
    )
    ax.add_collection(LineCollection(region, linewidth=0.15, colors="black", zorder=6))

    ax.set_title(short, fontsize=8, color="black")
    ax.axis("off")


    ax.set(xlim=(80000, 662000), ylim=(3500, 663500), aspect="equal")


    cax = ax.inset_axes([1.05, 0.15, 0.06, 0.70], transform=ax.transAxes)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap_cont)
    sm.set_array([])

    ticks = np.linspace(vmin, vmax, 3)
    if 0.0 not in np.round(ticks, 12):
        ticks = np.sort(np.unique(np.append(ticks, 0.0)))

    cbar = plt.colorbar(sm, cax=cax, orientation="vertical", ticks=ticks, format="%.2f")
    cbar.ax.tick_params(labelsize=7, width=0.5, length=2, colors="black")

    for spine in cax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_edgecolor("black")


# Save

out_pdf = OUT_DIR / f"fig_8_IR_ICE_spatial_slopes_{label}.pdf"
out_svg = OUT_DIR / f"fig_8_IR_ICE_spatial_slopes_{label}.svg"

fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0)
fig.savefig(out_svg, bbox_inches="tight", pad_inches=0)

plt.close(fig)
print("[DONE] Saved:", out_pdf)
print("[DONE] Saved:", out_svg)
