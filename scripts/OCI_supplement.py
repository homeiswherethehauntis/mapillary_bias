#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "LSOA_revised.csv"
COUNTS_PATH = ROOT / "data" / "raw" / "census_counts.csv.gz"
SHP_PATH = ROOT / "data" / "LSOA_joined_remodeling_noShapeArea.shp"
OUT_DIR = ROOT / "outputs" / "OCI"

GROUP_VARS = ["FP", "NWP", "NQP", "EP", "CP", "UEP", "SP"]
RATES = ["IP", "IA", "IR"]
ROADS = ["IR", "RC10", "RC20", "RC40"]


def check_circles(df):
    """Rebuild the polygon–circle sensitivity flags in Table S1."""
    import geopandas as gpd
    from shapely.geometry import Point
    from shapely.ops import unary_union

    gdf = gpd.read_file(SHP_PATH, columns=["LSOA21CD"]).to_crs(27700)
    polygons = gdf.set_index("LSOA21CD").loc[df.index, "geometry"]
    for rate in RATES:
        path = ROOT / "data" / f"satscan_input_{rate}" / f"{rate}.col.txt"
        clusters = pd.read_csv(path, sep=r"\s+", header=None)
        # SaTScan columns 10 and 14 (zero-based) are p-value and relative risk.
        low = clusters[(clusters[10] <= 0.05) & (clusters[14] < 1)]
        circles = [Point(x, y).buffer(radius, resolution=100)
                   for x, y, radius in low[[2, 3, 4]].to_numpy()]
        mask = polygons.intersects(unary_union(circles))
        np.testing.assert_array_equal(mask, df[f"{rate}_circle_low"])
        print(f"{rate}: verified {mask.sum()} LSOAs intersecting low-rate circles")


def standardise(df):
    """Table S3. Hold formal membership fixed and use national band weights."""
    pop = df["population"]
    rows = []
    details = []
    for group in ["NWP", "EP"]:
        count = df[group] * pop
        national = count.sum() / pop.sum()
        for rate in RATES:
            low = df[f"{rate}_class"] == "low"
            raw = count[low].sum() / pop[low].sum()
            row = dict(Group=group, Rate=rate, National_share=national, Share=raw, OCI=raw / national)
            for k in [5, 10, 20]:
                band = pd.qcut(df["density"], k, labels=False)
                all_pop = pop.groupby(band).sum()
                low_pop = pop[low].groupby(band).sum()
                if len(low_pop) != k:
                    raise ValueError(f"No low-{rate} residents in at least one density band.")
                share = count[low].groupby(band).sum() / low_pop
                reference = count.groupby(band).sum() / all_pop
                adjusted = np.average(share, weights=all_pop)
                row[f"OCI_{k}"] = adjusted / national
                if k == 10:
                    row["Share_10"] = adjusted
                    row["Deciles_above_1"] = (share > reference).sum()
                details.append(pd.DataFrame({
                    "Group": group, "Rate": rate, "Bands": k, "Band": all_pop.index + 1,
                    "Low_LSOAs": pop[low].groupby(band).size(),
                    "Low_weight": low_pop / low_pop.sum(), "National_weight": all_pop / pop.sum(),
                    "Low_share": share, "Reference_share": reference,
                }))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "Table_S3.csv", index=False)
    pd.concat(details).to_csv(OUT_DIR / "density_bands.csv", index=False)


def check_counts(df):
    """Table S4. Check each LSOA share and recompute OCIs from published counts."""
    counts = pd.read_csv(COUNTS_PATH, index_col="LSOA21CD").loc[df.index]
    np.testing.assert_array_equal(counts["population"], df["population"])
    rows = []
    for group in GROUP_VARS:
        n = counts[group + "_n"]
        d = counts[group + "_d"]  # All ages in the corresponding Census table
        np.testing.assert_allclose(n / d, df[group], rtol=0, atol=1e-9)
        row = dict(Group=group, Group_total=n.sum(), All_ages=d.sum())
        for rate in RATES:
            low = df[f"{rate}_class"] == "low"
            row[f"{rate}_OCI_counts"] = (n[low].sum() / d[low].sum()) / (n.sum() / d.sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "Table_S4.csv", index=False)


def correlations(df):
    """Tables S5 and S6. Each LSOA has equal weight, including those with no images."""
    cols = GROUP_VARS + RATES + ROADS[1:]
    ranks = df[cols + ["density"]].rank(method="average")
    raw = ranks.corr().loc[GROUP_VARS]

    # Regress both sets of ranks on the rank of population density.
    X = np.column_stack((np.ones(len(df)), ranks["density"]))
    Y = ranks[cols].to_numpy()
    residuals = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    partial = pd.DataFrame(residuals, columns=cols).corr().loc[GROUP_VARS]

    roads = pd.concat([raw[ROADS].add_suffix("_raw"), partial[ROADS].add_suffix("_partial")], axis=1)
    rates = raw[["density"]].copy()
    for rate in RATES:
        rates[rate + "_raw"] = raw[rate]
        rates[rate + "_partial"] = partial[rate]
    roads.to_csv(OUT_DIR / "Table_S5.csv", index_label="Group")
    rates.to_csv(OUT_DIR / "Table_S6.csv", index_label="Group")

    # Section 4.2: contrast low and high IR within high-IA clusters.
    sample = df[(df["IA_class"] == "high") & df["IR_class"].isin(["low", "high"])]
    print("RC at 20 m within high-IA clusters (fractions):")
    print(sample.groupby("IR_class")["RC20"].agg(["size", "median"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-circles", action="store_true", help="Verify Table S1 using LSOA polygons and scan circles")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH, index_col="LSOA21CD", float_precision="round_trip")
    if not df.index.is_unique or not df["population"].gt(0).all():
        raise ValueError("Expected one positive population per LSOA.")
    if df[GROUP_VARS + RATES + ROADS[1:] + ["population", "density"]].isna().any().any():
        raise ValueError("Missing Census or imagery values.")
    if args.check_circles:
        check_circles(df)
    standardise(df)
    check_counts(df)
    correlations(df)
    print(f"Saved Tables S3–S6 to: {OUT_DIR}")


if __name__ == "__main__":
    main()
