#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Enlarged ICE maps for Fig. S3A–G, using the Fig. 8 colour scale."""

from pathlib import Path
import json

from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm, to_rgb
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def regional_outlines(path):
    # The EPSG:27700 GeoJSON contains one region per line. Thin the outlines
    # only for display, leaving ICE locations at the original BNG centroids.
    lines = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.startswith('{ "type": "Feature"'):
                continue
            geometry = json.loads(line.rstrip().rstrip(","))["geometry"]
            polygons = geometry["coordinates"]
            if geometry["type"] == "Polygon":
                polygons = [polygons]
            for polygon in polygons:
                xy = np.asarray(polygon[0], dtype=float)[:, :2]
                if np.ptp(xy, axis=0).max() < 2000:
                    continue
                grid = np.round(xy / 450)
                keep = np.r_[True, np.any(np.diff(grid, axis=0), axis=1)]
                keep[-1] = True
                lines.append(xy[keep])
    if not lines:
        raise ValueError(f"Expected the supplied GeoJSON in EPSG:27700: {path}")
    return lines


def slope_cmap(base, alpha=0.95):
    # Blend the original gradient on white with a higher contrast ramp.
    t = np.linspace(-1, 1, 4096)
    light = alpha * np.rint(255 * base((t + 1) / 2)[:, :3]) + (1 - alpha) * 255

    def ramp(start, end):
        a, b = np.array([to_rgb(start), to_rgb(end)]) * 255
        return np.rint(a + np.abs(t[:, None]) * (b - a))

    dark = np.where(t[:, None] > 0, ramp("#A8A5DA", "#534080"), ramp("#74C2A1", "#20694E"))
    return ListedColormap(np.rint((light + dark) / 2) / 255)


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    OUT_DIR = ROOT / "outputs" / "figures"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary = ROOT / "data" / "Regions_December_2021_EN_BFC_2022_-2718764585271217414"
    region = regional_outlines(boundary / "regions_wales_england.geojson")
    custom_colors = ["#7CC0A2", "#DAEBD0", "white", "#D5EDF9", "#9294BB"]
    cmap = slope_cmap(LinearSegmentedColormap.from_list("custom_sym", custom_colors, N=256))
    labels = ["FP", "NWP", "NQP", "EP", "CP", "UEP", "SP"]
    full = (80000, 662000, 3500, 663500)
    london = (495000, 565000, 156000, 205000)

    # The same seven feature names and order are used in all three RF models.
    data = {}
    for basis in ("IP", "IA", "IR"):
        folder = ROOT / "outputs" / "ICE" / basis / "ICE_manual_output" / "low"
        data[basis] = pd.read_csv(folder / "all_slopes_low.csv")
    features = data["IP"].feature.unique()
    if len(features) != 7 or any(not np.array_equal(d.feature.unique(), features) for d in data.values()):
        raise ValueError("Expected the same seven features in RF order")

    for letter, label, feature in zip("ABCDEFG", labels, features):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6), height_ratios=[1.63, 1], layout="constrained")
        fig.suptitle(label)
        for j, (basis, frame) in enumerate(data.items()):
            df = frame[frame.feature == feature]
            limit = df.slope.abs().max()
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
            axes[0, j].set_title(basis, weight="bold")
            for ax, box in zip(axes[:, j], [full, london]):
                ax.add_collection(LineCollection(region, linewidth=0.23, colors="black", zorder=3))
                points = ax.scatter(df.BNG_E, df.BNG_N, c=df.slope, cmap=cmap, norm=norm, s=4.3, lw=0)
                ax.set(xlim=box[:2], ylim=box[2:], aspect="equal")
                ax.axis("off")
            axes[0, j].add_patch(Rectangle((london[0], london[2]), 70000, 49000, fill=False, lw=0.65))
            axes[1, j].add_patch(Rectangle((0, 0), 1, 1, transform=axes[1, j].transAxes,
                                          fill=False, edgecolor="grey", lw=0.6, clip_on=False))
            fig.colorbar(points, ax=axes[1, j], orientation="horizontal", shrink=0.78,
                         ticks=np.linspace(-limit, limit, 5), format="%.2f")
        axes[1, 0].text(-0.08, 0.5, "London", va="center", rotation=90, transform=axes[1, 0].transAxes)
        fig.savefig(OUT_DIR / f"fig_S3{letter}.pdf", bbox_inches="tight")
        plt.close(fig)
