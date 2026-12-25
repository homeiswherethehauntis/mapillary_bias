#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

# Paths
ROOT = Path(__file__).resolve().parents[1]

SHAP_VALUE_PATH = ROOT / "outputs" / "SHAP" / "IA" / "shap_values_low.npy"
X_VAL_PATH      = ROOT / "outputs" / "SHAP" / "IA" / "shap_X_val.csv"
LOWESS_DIR      = ROOT / "outputs" / "SHAP" / "IA" / "lowess_with_ci"
OUTPUT_DIR      = ROOT / "outputs" / "figures"

LOWESS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Outputs
OUT_PDF = OUTPUT_DIR / "fig_6_B.pdf"
OUT_SVG = OUTPUT_DIR / "fig_6_B.svg"

# Matplotlib style
mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.usetex": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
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
    }
)

# Feature mapping
feature_name_map = {
    "indicator_sex_female": "FP",
    "indicator_Ethnic_nonwhite": "NWP",
    "indicator_education_noqualification": "NQP",
    "indicator_age_elder": "EP",
    "indicator_age_children": "CP",
    "indicator_NS-SeC_unemployed": "UEP",
    "indicator_NS-SeC_students": "SP",
}
ordered_features = list(feature_name_map.keys())

# Lowess fit + bootstrap CI 
N_BOOT = 100
FRAC = 0.3
N_XI = 200
RNG = np.random.default_rng(42)

X_val = pd.read_csv(X_VAL_PATH)
shap_values_low = np.load(SHAP_VALUE_PATH) 


feature_cols = X_val.columns.tolist()

# Save CI per feature
for idx, feat in enumerate(feature_cols):
    x = X_val[feat].to_numpy(dtype=float)
    y = shap_values_low[:, idx].astype(float)

    # Guard: constant x
    if np.nanmin(x) == np.nanmax(x):
        xi = np.linspace(np.nanmin(x), np.nanmax(x) + 1e-9, N_XI)
    else:
        xi = np.linspace(np.nanmin(x), np.nanmax(x), N_XI)

    # Lowess on full data
    fitted = lowess(y, x, frac=FRAC, return_sorted=True)
    x_fit, y_fit = fitted[:, 0], fitted[:, 1]

    # Bootstrap CI on xi grid
    y_boot = np.zeros((N_BOOT, len(xi)), dtype=float)
    n = len(x)

    for b in range(N_BOOT):
        idxs = RNG.choice(n, size=n, replace=True)
        xb = x[idxs]
        yb = y[idxs]
        fb = lowess(yb, xb, frac=FRAC, return_sorted=True)

        
        xfb = fb[:, 0]
        yfb = fb[:, 1]
        
        if np.nanmin(xfb) == np.nanmax(xfb):
            y_boot[b] = np.full_like(xi, float(np.nanmean(yfb)))
        else:
            y_boot[b] = np.interp(xi, xfb, yfb)

    lower = np.percentile(y_boot, 2.5, axis=0)
    upper = np.percentile(y_boot, 97.5, axis=0)

    np.savez(
        LOWESS_DIR / f"lowess_{feat}_ci.npz",
        xi=xi,
        x_fit=x_fit,
        y_fit=y_fit,
        direct=np.interp(xi, x_fit, y_fit),
        lower=lower,
        upper=upper,
    )

# Helper: gradient background
purp_rgb = (0x92 / 255, 0x94 / 255, 0xBB / 255)
green_rgb = (0x7C / 255, 0xC0 / 255, 0xA2 / 255)

purp_cmap = LinearSegmentedColormap.from_list("purp_grad", [(*purp_rgb, 0.075), (*purp_rgb, 0.34)])
green_cmap = LinearSegmentedColormap.from_list("green_grad", [(*green_rgb, 0.075), (*green_rgb, 0.34)])


def draw_gradient(ax, x_start, x_end, cmap):
    y0, y1 = ax.get_ylim()
    if not (np.isfinite(x_start) and np.isfinite(x_end)) or (x_end <= x_start):
        return
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(
        grad,
        extent=(x_start, x_end, y0, y1),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        zorder=0,
    )


# Spread close labels and connect each to its interpolated zero crossing.
def place_top_labels_avoid_overlap(ax, xs):
    xmin, xmax = ax.get_xlim()
    raw = (xs - xmin) / (xmax - xmin)
    pos = raw.copy()
    for i in range(len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + 0.2 if i else 0.03)
    if len(pos) and pos[-1] > 0.98:
        pos[-1] = 0.98
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - 0.2)
    for x, start, end in zip(xs, raw, pos):
        ax.plot([start, end], [1, 1.07], transform=ax.transAxes,
                color="black", linewidth=0.45, clip_on=False)
        ax.text(end, 1.09, f"{x:.2%}", transform=ax.transAxes, fontsize=7,
                va="bottom", ha="left", rotation=48, rotation_mode="anchor")


#  Plot 
cm = 1 / 2.54
fig, axes = plt.subplots(
    2,
    4,
    figsize=(19 * cm, 10 * cm),  # slightly taller to avoid rotated text clipping
    sharey=False,
)

axes_flat = axes.flatten()
rng = np.random.default_rng(42)

for idx, feature in enumerate(ordered_features):
    ax = axes_flat[idx]

    # data
    x_all = X_val[feature].to_numpy(dtype=float)
    y_all = shap_values_low[:, feature_cols.index(feature)].astype(float)

    # load lowess+ci
    data = np.load(LOWESS_DIR / f"lowess_{feature}_ci.npz")
    xi = data["xi"]
    lower = data["lower"]
    upper = data["upper"]
    y_line = data["direct"]

    # Interpolate the zero crossings of the fitted LOWESS curve.
    sign = np.sign(y_line)
    zero_idx = np.where(np.diff(sign) != 0)[0]
    crossings = xi[zero_idx] - y_line[zero_idx] * (
        np.diff(xi)[zero_idx] / np.diff(y_line)[zero_idx]
    )
    print(feature_name_map[feature], "zero crossings (%):", np.round(crossings * 100, 2))

    # y-limits
    local_min = float(np.nanmin([np.nanmin(y_all), np.nanmin(lower)]))
    local_max = float(np.nanmax([np.nanmax(y_all), np.nanmax(upper)]))
    pad = (local_max - local_min) * 0.05 if local_max > local_min else 0.1
    y0, y1 = local_min - pad, local_max + pad
    ax.set_ylim(y0, y1)

    # Purple for positive fitted contributions, green for negative.
    segments = np.concatenate(([float(np.nanmin(xi))], crossings, [float(np.nanmax(xi))]))
    segments = np.sort(np.unique(segments))
    for j in range(len(segments) - 1):
        mid = (segments[j] + segments[j + 1]) / 2
        cmap = purp_cmap if np.interp(mid, xi, y_line) > 0 else green_cmap
        draw_gradient(ax, segments[j], segments[j + 1], cmap)

    # baseline
    ax.axhline(0, color="#4D4D4D", linestyle="--", linewidth=0.8)

    # scatter (subsample)
    n_samp = min(1000, len(x_all))
    sel = rng.choice(len(x_all), size=n_samp, replace=False)
    ax.scatter(
        x_all[sel],
        y_all[sel],
        facecolor="white",
        edgecolor="black",
        s=3,
        linewidth=0.2,
        zorder=2,
    )

    # Pointwise bootstrap envelope and fitted LOWESS on all validation rows
    ax.fill_between(xi, lower, upper, color="#62616B", alpha=0.28, lw=0, zorder=3)
    ax.plot(xi, y_line, color="#D83027", linewidth=1.0, zorder=5)

    # Zero crossings
    for tx in np.array(crossings, dtype=float):
        if np.isfinite(tx):
            ax.axvline(float(tx), color="black", linestyle="--", linewidth=0.8, zorder=4)

    ax.set_xlim(xi[0], xi[-1])
    place_top_labels_avoid_overlap(ax, crossings)

    # labels
    short = feature_name_map[feature]
    ax.set_xlabel(short, fontsize=8)
    ax.set_ylabel("SHAP", fontsize=8)

    # x ticks
    xmin = float(np.nanmin(xi))
    xmax = float(np.nanmax(xi))
    xmid = (xmin + xmax) / 2.0
    xt = [xmin, xmid, xmax]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v:.0%}" for v in xt])
    ax.tick_params(axis="x", width=0.5, length=2, colors="black")

    # y ticks: min/mid/max
    ymid = (y0 + y1) / 2.0
    yt = [y0, ymid, y1]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:.2f}" for v in yt])
    ax.tick_params(axis="y", width=0.5, length=2, colors="black")

    # spines
    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_linewidth(0.5)
        ax.spines[side].set_color("black")

# Legend panel
legend_ax = axes_flat[-1]
legend_ax.axis("off")
legend_elements = [
    Line2D([0], [0], marker="o", color="w", label="Samples",
           markerfacecolor="white", markeredgecolor="black", markersize=5),
    Line2D([0], [0], color="#D83027", lw=1.0, label="LOWESS"),
    Patch(fc="#62616B", alpha=0.28, label="95% envelope"),
    Line2D([0], [0], linestyle="--", color="black", lw=0.8, label="Zero crossing"),
]
legend_ax.legend(handles=legend_elements, loc="center", frameon=False, fontsize=8)

plt.tight_layout()


fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.1)
fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

print("[DONE] Saved:", OUT_PDF)
print("[DONE] Saved:", OUT_SVG)
