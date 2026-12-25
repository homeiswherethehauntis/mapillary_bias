#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional high-memory rebuild of IC, IR and road proximity coverage from raw data."""

from itertools import chain
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SHP_PATH = DATA_DIR / "LSOA_joined_remodeling.shp"
IMAGE_CSV = DATA_DIR / "raw" / "UK_mapillary_alltime_info.csv"
ROAD_PATHS = [
    DATA_DIR / "raw" / f"{country}-250101-free.shp" / "gis_osm_roads_free_1.shp"
    for country in ("england", "wales")
]
OUT_CSV = ROOT / "outputs" / "road_coverage" / "LSOA_coverage.csv"

# Settings
DISTANCES = (10, 20, 40)
ROAD_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "unclassified", "residential", "living_street", "service", "pedestrian",
    "footway", "cycleway", "path", "steps", "unknown",
]


def read_images(path, areas, batch_size=250000):
    # In the study export longitude and latitude are extracted from computed_geometry.
    # Do not substitute coordinates from the device geometry.
    polygons = areas.geometry.to_numpy()
    tree = shapely.STRtree(polygons)
    shapely.prepare(polygons)
    project = Transformer.from_crs(4326, 27700, always_xy=True)
    batches = []
    total = invalid = outside = 0
    for df in pd.read_csv(
        path, usecols=["id", "longitude", "latitude"], dtype={"id": "int64"},
        chunksize=batch_size, float_precision="round_trip",
    ):
        total += len(df)
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        valid = lon.between(-180, 180) & lat.between(-90, 90)
        invalid += (~valid).sum()
        x, y = project.transform(lon[valid].to_numpy(), lat[valid].to_numpy())

        # A point must lie strictly inside one LSOA. Use prepared polygons for the exact test.
        i, j = tree.query(shapely.points(x, y))
        inside = shapely.contains_xy(polygons[j], x[i], y[i])
        i, j = i[inside], j[inside]
        if len(np.unique(i)) != len(i):
            raise ValueError("A capture point falls inside multiple LSOAs.")
        outside += len(x) - len(i)
        batches.append(pd.DataFrame({
            "id": df.loc[valid, "id"].to_numpy()[i], "area": j, "x": x[i], "y": y[i],
        }))
    shapely.destroy_prepared(polygons)

    # Deduplicate globally after restriction to England and Wales, including across batches.
    images = pd.concat(batches, ignore_index=True)
    del batches
    duplicates = images.duplicated("id", keep="first")
    print(f"Records: {total:,}, invalid coordinates: {invalid:,}, outside: {outside:,}, "
          f"excess IDs: {duplicates.sum():,}")
    images = images.loc[~duplicates]
    counts = np.bincount(images["area"], minlength=len(areas))
    print(f"Distinct images: {counts.sum():,}, LSOAs without images: {(counts == 0).sum():,}", flush=True)
    # One index for the whole study area allows points in neighbouring LSOAs to contribute.
    return counts, cKDTree(images[["x", "y"]].to_numpy())


def read_roads(paths, batch_size=65536):
    batches = []
    for path in paths:
        n = pyogrio.read_info(path)["features"]
        for start in range(0, n, batch_size):
            df = pyogrio.read_dataframe(
                path, columns=["fclass"], skip_features=start, max_features=batch_size
            )
            roads = df.loc[df["fclass"].isin(ROAD_CLASSES)].to_crs(epsg=27700)
            batches.append(roads.geometry.to_numpy())
    return shapely.STRtree(np.concatenate(batches))


def line_coverage(net, points):
    """Length of the union of capture discs along the clipped network, in metres."""
    result = np.zeros(len(DISTANCES))
    if not points.n or net.is_empty:
        return result
    parts = shapely.get_parts(shapely.get_parts(net))
    coords, index = shapely.get_coordinates(parts, return_index=True)
    delta = np.diff(coords, axis=0)
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    keep = (np.diff(index) == 0) & (lengths > 0)
    origin = coords[:-1][keep]
    length = lengths[keep]
    np.testing.assert_allclose(length.sum(), net.length, atol=1e-6, rtol=1e-10)
    vector = delta[keep] / length[:, None]

    # Split long segments to limit candidate pairs without approximating distances.
    copies = np.ceil(length / 60).astype(int)
    ids = np.repeat(np.arange(len(copies)), copies)
    step = np.arange(len(ids)) - (np.cumsum(copies) - copies)[ids]
    unit = vector[ids]
    span = (length / copies)[ids]
    starts = origin[ids] + (step * span)[:, None] * unit
    mids = starts + 0.5 * unit * span[:, None]

    for start in range(0, len(span), 512):
        batch = slice(start, start + 512)
        neighbours = points.query_ball_point(
            mids[batch], span[batch] / 2 + max(DISTANCES) + 1e-7, return_sorted=False
        )
        count = np.fromiter(map(len, neighbours), dtype=np.int64)
        if not count.any():
            continue
        seg = np.repeat(np.arange(len(count)), count)
        ids = np.fromiter(chain.from_iterable(neighbours), dtype=np.int64, count=len(seg))
        delta = points.data[ids] - starts[start + seg]
        u = unit[start + seg]
        along = delta[:, 0] * u[:, 0] + delta[:, 1] * u[:, 1]
        perp2 = (delta[:, 0] * u[:, 1] - delta[:, 1] * u[:, 0]) ** 2
        for j, radius in enumerate(DISTANCES):
            within = perp2 < radius ** 2
            if not within.any():
                continue
            half_width = np.sqrt(radius ** 2 - perp2[within])
            q = seg[within]
            lo = np.maximum(0, along[within] - half_width)
            hi = np.minimum(span[start + q], along[within] + half_width)
            ok = hi > lo
            if not ok.any():
                continue
            # Separate 64 m slots for segments up to 60 m. Merge overlapping intervals.
            offset = 64.0 * q[ok]
            left, right = offset + lo[ok], offset + hi[ok]
            order = np.argsort(left, kind="stable")
            prev = np.r_[-1.0, np.maximum.accumulate(right[order])[:-1]]
            width = (hi[ok] - lo[ok])[order]
            result[j] += np.maximum(0, width - np.maximum(0, prev - left[order])).sum()

    if np.any(np.diff(result) < -1e-6) or result[-1] > net.length + 1e-5:
        raise ValueError("Inconsistent road proximity lengths.")
    result[np.abs(result - net.length) < 1e-7] = net.length
    return result


def main():
    areas = gpd.read_file(SHP_PATH, columns=["LSOA21CD"]).to_crs(epsg=27700)
    if not areas["LSOA21CD"].is_unique or not areas.geometry.is_valid.all():
        raise ValueError("Check LSOA codes and polygon geometries.")
    counts, points = read_images(IMAGE_CSV, areas)
    roads = read_roads(ROAD_PATHS)

    # Clip separately in each LSOA so roads on a shared boundary count in both.
    rows = []
    for code, polygon, count in zip(areas["LSOA21CD"], areas.geometry, counts):
        nearby = roads.query(polygon, predicate="intersects")
        clipped = shapely.intersection(roads.geometries[nearby], polygon)
        net = shapely.union_all(clipped[shapely.length(clipped) > 0])
        length = net.length
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"No eligible road length in {code}")
        covered = line_coverage(net, points)
        row = {"LSOA21CD": code, "IC": count, "road_km": length / 1000, "IR": count * 1000 / length}
        for radius, metres in zip(DISTANCES, covered):
            row[f"near{radius}_km"] = metres / 1000
            row[f"RC{radius}"] = metres / length
        rows.append(row)

    results = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_CSV, index=False)
    total_km = results["road_km"].sum()
    print(f"Total road length: {total_km:,.2f} km")
    for radius in DISTANCES:
        rc = results[f"near{radius}_km"].sum() / total_km
        print(f"National RC at {radius} m: {rc:.2%}")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
