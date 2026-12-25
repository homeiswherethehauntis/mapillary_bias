#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd

# Paths
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "LSOA_revised.csv"

# Output directory
OUT_DIR = ROOT / "outputs" / "OCI" / "IA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "OCI_results.csv"

# Settings
GROUP_VARS = {
    "FP": "Sex Female",
    "NWP": "Ethnic Nonwhite",
    "NQP": "Education Noqualification",
    "EP": "Age Elder",
    "CP": "Age Children",
    "UEP": "Ns Sec Unemployed",  # NS-SEC: never worked or long-term unemployed
    "SP": "Ns Sec Students",
}

JOIN_KEY = "LSOA21CD"
POP_COL = "population"

# Main Execution
def main():
    print("Running OCI calculation for IA...")
    print(f"Reading CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, index_col=JOIN_KEY)
    if not df.index.is_unique:
        raise ValueError("Expected one row per LSOA.")

    # Use formal members of significant low-rate clusters for Figure 4.
    # Polygon–circle intersections are a sensitivity check only (Table S1).
    low_mask = df["IA_class"].eq("low")
    circle_mask = df["IA_circle_low"].eq(1)
    if not low_mask.any() or not circle_mask.any():
        raise ValueError("Missing low-rate cluster members.")
    if not df[POP_COL].gt(0).all() or not df[list(GROUP_VARS)].notna().all().all():
        raise ValueError("Check population and Census shares.")

    print(f"Low-rate cluster population: {df.loc[low_mask, POP_COL].sum()}")
    print(f"Total population: {df[POP_COL].sum()}")

    # Weight the unrounded Census shares by the number of residents.
    # Include all LSOAs, even those outside clusters, in the reference.
    results = []
    for var, group_name in GROUP_VARS.items():
        p_total = np.average(df[var], weights=df[POP_COL])
        p_low = np.average(df.loc[low_mask, var], weights=df.loc[low_mask, POP_COL])
        p_circle = np.average(df.loc[circle_mask, var], weights=df.loc[circle_mask, POP_COL])
        results.append((group_name, p_low / p_total, p_circle / p_total))

    # Output
    print(f"LSOAs: {low_mask.sum()} formal, {circle_mask.sum()} circle")
    ori_df = pd.DataFrame(results, columns=["Group", "OCI", "OCI_circle"])
    print(ori_df.to_string(index=False))
    ori_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved OCI results to: {OUT_PATH}")

if __name__ == "__main__":
    main()
