#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
import subprocess

import numpy as np
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "SaTScan"
EXPOSURES = {"IP": "population", "IA": "area_km2", "IR": "road_km"}


def run_scan(engine, rate, folder):
    # Run in a separate folder so archived results are never overwritten.
    output = OUT_DIR / rate
    output.mkdir(parents=True, exist_ok=True)
    prm = (folder / f"{rate}.prm").read_text(encoding="utf-8")
    for key, ext in [("CaseFile", "cas"), ("PopulationFile", "pop"), ("CoordinatesFile", "geo")]:
        name = f"{rate}.{ext}"
        prm = prm.replace(f"{key}={name}", f"{key}={folder / name}")
    prm = prm.replace(f"ResultsFile={rate}.txt", f"ResultsFile={output / rate}.txt")
    path = output / f"{rate}.prm"
    path.write_text(prm, encoding="utf-8")
    subprocess.run([str(engine.resolve()), str(path)], cwd=output, check=True)
    return output


def check_scan(df, rate, engine):
    folder = DATA_DIR / f"satscan_input_{rate}"
    cases = pd.read_csv(folder / f"{rate}.cas", sep=r"\s+", header=None, index_col=0)
    exposure = pd.read_csv(folder / f"{rate}.pop", sep=r"\s+", header=None, index_col=0)
    xy = pd.read_csv(folder / f"{rate}.geo", sep=r"\s+", header=None, index_col=0)
    if any(not table.index.equals(df.index) for table in (cases, exposure, xy)):
        raise ValueError(f"Check {rate} location IDs and order.")
    np.testing.assert_array_equal(cases[1], df["IC"])
    np.testing.assert_allclose(exposure[2], df[EXPOSURES[rate]], rtol=1e-9, atol=0)
    np.testing.assert_allclose(df["IC"] / df[EXPOSURES[rate]], df[rate], rtol=1e-12)

    result = run_scan(engine, rate, folder) if engine else folder
    clusters = pd.read_csv(result / f"{rate}.col.txt", sep=r"\s+", header=None)
    clusters = clusters.loc[clusters[10] <= 0.05].set_index(0)
    # Use the formal location-to-cluster assignments. The original IP and IA
    # membership IDs are unchanged after deduplication. Take counts from IC.
    gis = pd.read_csv(result / f"{rate}.gis.txt", sep=r"\s+", header=None, usecols=[0, 1, 2])
    members = gis.loc[gis[2] <= 0.05].set_index(0, verify_integrity=True)
    if not members.index.isin(df.index).all() or not members[1].isin(clusters.index).all():
        raise ValueError(f"Unknown {rate} location or cluster.")

    labels = df[["LSOA21CD"]].copy()
    labels["ClusterID"] = members[1].astype("Int64")
    rr = labels["ClusterID"].map(clusters[14])
    labels["ClusterType"] = np.where(rr.isna(), "unclassified", np.where(rr > 1, "high", "low"))
    np.testing.assert_array_equal(labels["ClusterType"], df[f"{rate}_class"])
    np.testing.assert_array_equal(labels["ClusterID"].fillna(0), df[f"{rate}_cluster"].fillna(0))
    groups = df.groupby(labels["ClusterID"])
    np.testing.assert_array_equal(groups.size().loc[clusters.index], clusters[8])
    np.testing.assert_array_equal(groups["IC"].sum().loc[clusters.index], clusters[11])

    # Check membership without changing the row order used for the RF split.
    model = pd.read_csv(folder / f"matched_lsoas_from_clusters_{rate}.csv", index_col="LSOA21CD")
    expected = labels.loc[labels["ClusterID"].notna()].set_index("LSOA21CD")
    if not model.index.is_unique or set(model.index) != set(expected.index):
        raise ValueError(f"Check {rate} model population.")
    for col in ["ClusterID", "ClusterType"]:
        np.testing.assert_array_equal(model[col], expected.loc[model.index, col])
    labels.to_csv(OUT_DIR / f"{rate}_membership.csv")
    print(f"{rate}: {len(clusters)} clusters, {len(model):,} members")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, help="Optional SaTScan 10.3.1 batch executable")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_DIR / "LSOA_revised.csv", index_col="location", float_precision="round_trip")
    for metric in EXPOSURES:
        check_scan(data, metric, args.engine)
