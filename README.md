# Anonymous Review Repository

## Reproduction Guide for Reviewers
The Python scripts are named according to their corresponding figures in the manuscript. Panels A, B and C in Figures 3–8 refer to images per resident (IP), per square kilometre of land (IA) and per kilometre of road (IR), respectively.

Use Python 3.12 and install the packages with `python -m pip install -r requirements.txt`. Use Git LFS to retrieve the boundary files for the maps. Run the scripts from the repository root, e.g. `python scripts/RF_IP.py`. Results are written to `outputs/`.

### 1. Pre-requisite Analysis
The revised LSOA data and scan results are included. Rebuilding the national road network or rerunning SaTScan is optional.

| Target Figure | Run These First (Pre-requisites) | Purpose |
| :--- | :--- | :--- |
| **Figs 2–3** | `satscan.py` | Check the scan inputs, cluster membership and model samples against the revised data |
| **Fig 4** | `OCI_IP.py`, `OCI_IA.py`, `OCI_IR.py` | Calculate the Over-concentration Index for formal members and the polygon–circle sensitivity analysis (Table S1) |
| **Fig 5** | `RF_IP.py`, `RF_IA.py`, `RF_IR.py`, then `SHAP_IP.py`, `SHAP_IA.py`, `SHAP_IR.py` | Fit the balanced random forests (Table S2) and explain the predicted probability of low-rate cluster membership |
| **Fig 6** | SHAP results from Fig 5 | Fit LOWESS curves and identify zero crossings |
| **Fig 7** | `SHAP_INTERACTION_IP.py`, `SHAP_INTERACTION_IA.py`, `SHAP_INTERACTION_IR.py` | Compute signed SHAP interactions using the fitted models |
| **Fig 8** | `ICE_IP.py`, `ICE_IA.py`, `ICE_IR.py` | Calculate Individual Conditional Expectation (ICE) slopes using the fitted models |

Run `python scripts/OCI_supplement.py` for population-density standardisation, the Census denominator check and Spearman correlations before and after adjustment for density (Tables S3–S6). Add `--check-circles` to rebuild the polygon–circle intersection flags from the full boundaries.

### 2. Generating Figures
Run the corresponding `fig_*.py` scripts after the steps above. The scripts produce the individual panels. For Figure 5 the `_left` scripts include the beeswarm and mean absolute SHAP bars. The `_right` scripts give optional percentage summaries. Figure 6 panels also provide the enlarged curves in Figure S1. For Figure 7 use the `_left` scripts for the heatmaps (signed means multiplied by 1,000) and the `_right` scripts for the boxplots in Figure S2 (unscaled values). Run `fig_S3.py` after all three ICE analyses for the enlarged maps.

## Data
`data/LSOA_revised.csv` contains all 35,672 LSOAs in England and Wales, including 10,488 without images. It supplies the revised counts, rates, Census shares, road lengths, proximity coverage and scan assignments. `data/queen_edges.csv` stores each neighbouring pair once for Figure 2B.

- **Mapillary** (https://www.mapillary.com/). The export through 25 February 2025 contained 26,170,099 records. Excluding 438,688 records without valid `computed_geometry` coordinates, 2,351,870 outside England and Wales and 37 excess records with duplicate IDs left 23,379,504 images. The image-level export is not included.
- **2021 Census** (https://www.ons.gov.uk/census). `data/raw/census_counts.csv.gz` gives the numerator (`_n`) and all-age denominator (`_d`) from each corresponding table in Table S4. UEP refers to residents who have never worked or are long-term unemployed (NS-SEC). The other indicators are female residents (FP), non-white residents (NWP), residents aged 65 or over (EP), children aged 0–15 (CP), residents without formal qualifications (NQP) and full-time students (SP).
- **Roads** (© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)). We used the January 2025 Geofabrik extracts for [England](https://download.geofabrik.de/europe/united-kingdom/england-250101-free.shp.zip) and [Wales](https://download.geofabrik.de/europe/united-kingdom/wales-250101-free.shp.zip). IR uses all images in each LSOA. RC10, RC20 and RC40 are the fractions of road length within 10, 20 and 40 m of at least one capture point. National RC is the sum of the lengths within the specified distance divided by the sum of road lengths.

### Optional reconstruction
- `scripts/road_coverage.py` uses the 20 road classes listed in the script. It expects the two archives extracted under `data/raw/` in folders named `england-250101-free.shp` and `wales-250101-free.shp`, and `data/raw/UK_mapillary_alltime_info.csv` with `id`, `longitude` and `latitude` extracted from `computed_geometry`. This high-memory step writes `outputs/road_coverage/LSOA_coverage.csv`. Compare by `LSOA21CD`.
- To rerun the three scans, use `python scripts/satscan.py --engine /path/to/satscan64` with SaTScan 10.3.1. All scans use the same counts and centroids. The exposure is population, land area or road length. The script checks significant members against the supplied labels and writes the new results under `outputs/SaTScan/`.

The original IP and IA model samples retain their row order and three-decimal predictors for the stratified split (seed 42). Removing repeated IDs did not change their cluster assignments. Use the revised table and updated `.cas` and `.col.txt` files for counts and cluster statistics. The original IP and IA `.gis.txt` files are used only for membership. Earlier scan reports, model files and plots under `data/` are retained for reference. The revised scripts read fitted models and explanations from `outputs/`.
