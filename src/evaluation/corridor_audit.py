"""Quantify corridor filtering and identify windows with boundary imbalance."""

import argparse
import csv
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from src.evaluation.cache_report import MODELS
from src.common_utility.units import Units


def _one(cache_dir, pattern):
    matches = glob.glob(str(Path(cache_dir) / pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one cache file for {pattern}, found {len(matches)}")
    return matches[0]


def audit(cache_dir, recording, matched_csv, output_dir):
    with (Path(output_dir) / "coverage.json").open(encoding="utf-8") as stream:
        coverage = json.load(stream)
    if coverage["recording"] != recording:
        raise ValueError("Coverage recording differs from the requested audit")
    settings = coverage["run_metadata"]["CTM"]["settings"]
    geo_hash = settings["geo_hash"]
    dt = float(settings["dt_seconds"])
    speed = float(settings["free_flow_speed_km_h"])
    boundary_hash = hashlib.md5(
        f"dt={dt * Units.S}, free_flow_speed={speed * Units.KM_PER_HR}".encode()
    ).hexdigest()
    corridor = pl.read_csv(_one(cache_dir, f"{recording}_vehicle_on_corridor_{geo_hash}.csv"))
    retained = pl.read_csv(_one(cache_dir, f"{recording}_fully_process_vehicles_{geo_hash}.csv"))
    counts = pl.read_csv(_one(cache_dir, f"{recording}_cumulative_counts_boundary_v4_{boundary_hash}_{geo_hash}.csv"))
    n_links = corridor["link_id"].n_unique()
    first_time = corridor["trajectory_time"].min()
    tracks = corridor.group_by("track_id").agg(
        pl.len().alias("rows"),
        pl.col("link_id").n_unique().alias("links"),
        pl.col("trajectory_time").min().alias("first_time"),
        (pl.cov("lon", "lat") / pl.col("lon").var()).alias("slope"),
    ).with_columns(
        (pl.col("slope") > 0.5).fill_null(False).alias("slope_rejected"),
        (pl.col("links") < n_links).alias("missing_link"),
        (pl.col("first_time") == first_time).alias("first_frame"),
    )
    excluded = pl.col("slope_rejected") | pl.col("missing_link") | pl.col("first_frame")
    summary = {
        "recording": recording,
        "corridor_rows": corridor.height,
        "corridor_tracks": tracks.height,
        "retained_rows": retained.height,
        "retained_tracks": retained["track_id"].n_unique(),
        "links_required_for_retention": n_links,
        "slope_rejected_tracks": int(tracks["slope_rejected"].sum()),
        "missing_link_tracks": int(tracks["missing_link"].sum()),
        "first_frame_tracks": int(tracks["first_frame"].sum()),
        "excluded_tracks_union": tracks.filter(excluded).height,
        "note": "Exclusion categories overlap; slope>0.5 is the current code's minor-road heuristic, not a validated turn label.",
    }
    with Path(matched_csv).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        matched = list(reader)
    if not fields or not matched:
        raise ValueError("Matched comparison is empty")
    clean = {}
    residual_count = 0
    frame_count = 0
    for key, group in counts.group_by("link_id"):
        link = int(key[0] if isinstance(key, tuple) else key)
        group = group.sort("trajectory_time")
        times = group["trajectory_time"].to_numpy()
        occupancy = group["current_number_of_vehicles"].to_numpy()
        entries = group["link_entry"].to_numpy()
        exits = group["link_exit"].to_numpy()
        # Entry at time t covers the preceding frame; exit at t covers the
        # following frame. For the transition t-1 -> t, pair entry_t with
        # exit_(t-1).
        violations = np.abs(np.diff(occupancy) - entries[1:] + exits[:-1]) > 1e-9
        prefix = np.concatenate(([0], np.cumsum(violations)))
        residual_count += int(violations.sum())
        frame_count += len(violations)
        clean[link] = times, prefix
    clean_rows = []
    for row in matched:
        link = int(row["link_id"])
        start = float(row["interval_start_s"])
        end = float(row["interval_end_s"])
        times, prefix = clean[link]
        left = np.searchsorted(times, start, side="right")
        right = np.searchsorted(times, end + 1e-9, side="right")
        if start < times[0] or end > times[-1] + 1e-9:
            continue
        if prefix[right - 1] == prefix[left - 1]:
            clean_rows.append(row)
    summary.update({"boundary_frames": frame_count, "imbalanced_boundary_frames": residual_count,
                    "matched_windows": len(matched), "conservation_clean_windows": len(clean_rows)})
    for name, rows in (("all", matched), ("conservation_clean", clean_rows)):
        flow_rows = [row for row in rows if row.get("downstream_flow_observed", "True") == "True"]
        summary[f"{name}_flow_observed_windows"] = len(flow_rows)
        summary[f"{name}_mean_observed_density_veh_km"] = (
            sum(float(row["observed_vehicles"]) * 1000 / float(row["link_length_m"]) for row in rows) / len(rows)
            if rows else None)
        summary[f"{name}_mean_observed_flow_veh_h"] = (
            sum(float(row["observed_downstream_flow_veh_h"]) for row in flow_rows) / len(flow_rows)
            if flow_rows else None)
        summary[f"{name}_zero_occupancy_fraction"] = (
            sum(float(row["observed_vehicles"]) == 0 for row in rows) / len(rows)
            if rows else None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "corridor_audit.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    with (output_dir / "matched_conservation_clean.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean_rows)
    with (output_dir / "scores_conservation_clean.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["recording", "model", "metric", "n", "mae", "rmse"])
        writer.writeheader()
        for model in MODELS:
            for metric, observed, predicted in (
                ("density_veh_km", "observed_vehicles", "vehicles"),
                ("downstream_flow_veh_h", "observed_downstream_flow_veh_h", "downstream_flow_veh_h"),
            ):
                errors = [(float(row[f"{model}_{predicted}"]) - float(row[observed])) *
                          (1000 / float(row["link_length_m"]) if metric == "density_veh_km" else 1)
                          for row in clean_rows
                          if metric == "density_veh_km" or
                          row.get("downstream_flow_observed", "True") == "True"]
                if not errors:
                    continue
                writer.writerow({"recording": recording, "model": model, "metric": metric,
                                 "n": len(errors), "mae": sum(map(abs, errors)) / len(errors),
                                 "rmse": math.sqrt(sum(error * error for error in errors) / len(errors))})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("matched_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cache-dir", default=".cache")
    args = parser.parse_args()
    print(json.dumps(audit(args.cache_dir, args.recording, args.matched_csv, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
