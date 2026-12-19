"""Export independent observations and five-model predictions for ``matched.py``.

Observations are read from two preprocessing artifacts:
``<cache>/<recording>_density_entry_exit_<geo>.csv`` (vehicles on each cell at
each 0.04 s frame) and ``<cache>/<recording>_link_boundary_counts_<version>_<geo>.csv``
(departures from each link during the following frame, counted when a
vehicle's link changes). They are never read from a model result. Predictions are read from the five
model result caches and converted from rates back to interval counts.

Every exported row is one non-overlapping interval ``[t, t + step)`` whose start
lies on the recording-clock grid ``origin + k * step``. Occupancy is the number
of vehicles on the link at the interval end; the boundary count is the number of
vehicles leaving the link during the interval. Each link's
downstream boundary is identified by the corridor intersection at which its
last cell ends.

Usage::

    python -m src.evaluation.export_matched d1_20181029_0800_0830 \
        --parameter-hash b31e4399e7449a89e29208bafe9acf6d \
        --output-dir .cache/evaluation/protocol/export

Each call writes ``<output-dir>/<recording>/`` and refreshes
``<output-dir>/manifest.json`` from every exported recording in the directory.
"""

import argparse
import csv
import glob
import hashlib
import json
import math
from pathlib import Path

import polars as pl

from src.preprocessing.data_loader import DataLoader

LINK_BOUNDARY_VERSION = DataLoader.LINK_BOUNDARY_VERSION

MODEL_DIRS = {"ctm": "CTM", "pq": "PointQueue", "sq": "SpatialQueue", "ltm": "LTM", "pw": "PW"}
CELL_MODELS = ("ctm", "pw")
FRAME_S = 0.04
TICKS_PER_S = 25
OBS_FIELDS = ("recording", "link_id", "interval_start_s", "interval_end_s", "boundary_id",
              "link_length_m", "observed_link_vehicles", "observed_boundary_count")
PRED_FIELDS = ("recording", "link_id", "interval_start_s", "interval_end_s", "boundary_id",
               "cell_id", "cell_length_m", "predicted_cell_vehicles", "predicted_boundary_count",
               "observed_cell_vehicles")
EARTH_RADIUS_M = 6371008.8
# Corridor geometry of traffic_lights.csv with 15 km/h x 5 s cells (GeoLoader
# geometry version 2: UTM lengths, equal cells). Version 1, hash aec40973,
# measured lengths in Web Mercator and overstated them by about 27%.
# tests/evaluation/test_geo_hash.py checks this value against GeoLoader.
GEO_HASH = "587a4b8b"


def link_boundary_csv(cache_dir, recording, geo_hash=GEO_HASH):
    """Link arrivals and departures counted from link membership (DataLoader.get_link_boundary_counts_file)."""
    return Path(cache_dir) / f"{recording}_link_boundary_counts_{LINK_BOUNDARY_VERSION}_{geo_hash}.csv"


def _tick(seconds):
    ticks = seconds * TICKS_PER_S
    rounded = round(ticks)
    if abs(ticks - rounded) > 1e-6:
        raise ValueError(f"Time {seconds} s is not on the {FRAME_S} s trajectory grid")
    return int(rounded)


def _seconds(tick):
    return f"{tick / TICKS_PER_S:.2f}"


def _distance_m(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((phi2 - phi1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def corridor_geometry(cells_csv, nodes_csv, links, tolerance_m=1.0):
    """Return cell lengths, link length, and downstream boundary for each link.

    The downstream boundary of a link is the intersection (row of ``nodes_csv``,
    numbered from 1 in file order) at which the link's last cell ends.
    """
    cells = pl.read_csv(cells_csv).sort(["link_id", "cell_id"])
    nodes = pl.read_csv(nodes_csv).to_dicts()
    geometry = {}
    for link in links:
        rows = cells.filter(pl.col("link_id") == link).to_dicts()
        if not rows:
            raise ValueError(f"Link {link} is absent from {cells_csv}")
        ids = [int(row["cell_id"]) for row in rows]
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(f"Link {link} cells are not numbered 1..n: {ids}")
        for previous, current in zip(rows, rows[1:]):
            gap = _distance_m(previous["cell_end_lat"], previous["cell_end_lon"],
                              current["cell_start_lat"], current["cell_start_lon"])
            if gap > tolerance_m:
                raise ValueError(f"Link {link} cells {previous['cell_id']} and {current['cell_id']} are not contiguous ({gap:.2f} m)")
        end_lat, end_lon = rows[-1]["cell_end_lat"], rows[-1]["cell_end_lon"]
        distances = [_distance_m(end_lat, end_lon, node["lat"], node["lon"]) for node in nodes]
        index = min(range(len(nodes)), key=distances.__getitem__)
        if distances[index] > tolerance_m:
            raise ValueError(f"Link {link} ends {distances[index]:.2f} m from the nearest intersection")
        geometry[link] = {
            "cell_lengths_m": [float(row["cell_length_meters"]) for row in rows],
            "link_length_m": float(sum(row["cell_length_meters"] for row in rows)),
            "boundary_id": f"I{index + 1}",
            "boundary_lat": float(nodes[index]["lat"]),
            "boundary_lon": float(nodes[index]["lon"]),
            "boundary_offset_m": distances[index],
        }
    return geometry


def observations(density_csv, boundary_csv, links, geometry, step_s, origin_s=0.0):
    """Observed link occupancy at interval end and link departures during it.

    Cell occupancies come from ``density_csv``; departures come from
    ``boundary_csv`` (a vehicle departs when its link changes), whose link
    occupancy must equal the sum of the cell occupancies at every frame.
    Returns ``(link_rows, cell_rows)`` keyed by ``(link, start_tick)``.
    """
    step = _tick(step_s)
    origin = _tick(origin_s)
    frame = (pl.read_csv(density_csv, columns=["trajectory_time", "link_id", "cell_id", "exit_count", "on_cell"])
             .filter(pl.col("link_id").is_in(list(links)))
             .with_columns((pl.col("trajectory_time") * TICKS_PER_S).round().cast(pl.Int64).alias("tick")))
    residue = frame.select(((pl.col("trajectory_time") * TICKS_PER_S) - pl.col("tick")).abs().max()).item()
    if residue > 1e-6:
        raise ValueError(f"{density_csv} has times off the {FRAME_S} s grid")
    if frame.select(pl.struct("link_id", "cell_id", "tick").is_duplicated().any()).item():
        raise ValueError(f"{density_csv} has duplicate link/cell/time rows")
    boundary = (pl.read_csv(boundary_csv, columns=["trajectory_time", "link_id", "link_exit_count", "on_link"])
                .filter(pl.col("link_id").is_in(list(links)))
                .with_columns((pl.col("trajectory_time") * TICKS_PER_S).round().cast(pl.Int64).alias("tick")))
    link_rows, cell_rows = {}, {}
    for link in links:
        n_cells = len(geometry[link]["cell_lengths_m"])
        part = frame.filter(pl.col("link_id") == link)
        if sorted(part["cell_id"].unique().to_list()) != list(range(1, n_cells + 1)):
            raise ValueError(f"Link {link} observation cells differ from the corridor geometry")
        ticks = part["tick"].unique().sort()
        first, last = int(ticks.min()), int(ticks.max())
        if len(ticks) != last - first + 1 or part.height != len(ticks) * n_cells:
            raise ValueError(f"Link {link} observations are not complete on the {FRAME_S} s grid")
        occupancy = part.pivot(on="cell_id", index="tick", values="on_cell").sort("tick")
        cells_by_tick = {row["tick"]: [float(row[str(cell)]) for cell in range(1, n_cells + 1)]
                         for row in occupancy.to_dicts()}
        departures = boundary.filter(pl.col("link_id") == link).sort("tick")
        if departures["tick"].to_list() != ticks.to_list():
            raise ValueError(f"Link {link} boundary counts and cell observations cover different frames")
        on_cells = part.group_by("tick").agg(pl.col("on_cell").sum()).sort("tick")["on_cell"].to_numpy()
        if (abs(on_cells - departures["on_link"].to_numpy()) > 1e-9).any():
            raise ValueError(f"Link {link} boundary file occupancy differs from the cell occupancies")
        exits = departures["link_exit_count"].to_list()
        before = [0.0]
        for value in exits:
            before.append(before[-1] + float(value))
        start = first + (-(first - origin)) % step
        while start + step <= last:
            end = start + step
            cell_rows[(link, start)] = cells_by_tick[end]
            link_rows[(link, start)] = {
                "vehicles": sum(cells_by_tick[end]),
                # link_exit_count at frame tau counts departures during [tau, tau + 0.04).
                "count": before[end - first] - before[start - first],
            }
            start += step
    return link_rows, cell_rows


def _result_file(cache_dir, model_dir, recording, geo_hash, parameter_hash):
    pattern = str(Path(cache_dir) / model_dir / f"{recording}_{geo_hash}_{parameter_hash}.json")
    matches = [path for path in glob.glob(pattern) if not path.endswith(".version.json")]
    if len(matches) != 1:
        raise ValueError(f"Expected one result file matching {pattern}, found {len(matches)}")
    return Path(matches[0])


def _nonnegative(value, label):
    value = float(value)
    if not math.isfinite(value) or value < -1e-8:
        raise ValueError(f"{label}: invalid value {value}")
    return max(0.0, value)


def _last(mapping):
    return float(mapping[max(mapping, key=float)])


def _model_values(model, row, geometry, dt_s):
    """Return (cell lengths, predicted cell vehicles, predicted count, echoed obs vehicles, echoed obs count)."""
    if model == "ctm":
        lengths = [float(value) for value in row["cell_lengths_m"]]
        vehicles = list(row["new_occupancy"])
        count = row["new_outflow"][-1] * dt_s / 3600
        echoed_vehicles = sum(row["next_occupancy"])
        if abs(float(row["dt_seconds"]) - dt_s) > 1e-9:
            raise ValueError("CTM row time step differs from the run settings")
    elif model == "pw":
        lengths = [float(value) for value in row["cell_lengths"]]
        vehicles = [density * length for density, length in zip(row["new_densities"], lengths)]
        count = row["outflow"][-1] * dt_s / 3600
        echoed_vehicles = sum(density * length for density, length in zip(row["next_densities"], lengths))
    else:
        lengths = [geometry["link_length_m"]]
        vehicles = [row["new_occupancy"]]
        count = row["new_outflow"] * dt_s / 3600
        echoed_vehicles = row["next_occupancy"]
        if model == "ltm" and abs(float(row["link_length_m"]) - geometry["link_length_m"]) > 1e-4:
            raise ValueError("LTM link length differs from the corridor geometry")
    if model in CELL_MODELS:
        expected = geometry["cell_lengths_m"]
        if len(lengths) != len(expected) or any(abs(a - b) > 1e-4 for a, b in zip(lengths, expected)):
            raise ValueError(f"{model} cell lengths differ from the corridor geometry")
    echoed_count = _last(row["actual_outflow"]) * dt_s / 3600
    return lengths, vehicles, count, echoed_vehicles, echoed_count


def export_recording(recording, output_dir, cache_dir=".cache", geo_hash=GEO_HASH,
                     parameter_hash=None, model_hashes=None, links=(1, 2, 3, 4),
                     step_s=5.0, origin_s=0.0, nodes_csv="traffic_lights.csv",
                     echo_tolerance=1e-6, signal_version=None):
    """Write observations, five prediction files, boundaries, and provenance for one recording."""
    model_hashes = dict(model_hashes or {})
    for model in MODEL_DIRS:
        model_hashes.setdefault(model, parameter_hash)
        if model_hashes[model] is None:
            raise ValueError(f"No parameter hash for {model}")
    links = tuple(sorted(set(int(link) for link in links)))
    cache_dir = Path(cache_dir)
    out = Path(output_dir) / recording
    out.mkdir(parents=True, exist_ok=True)

    cells_csv = cache_dir / f"cells_{geo_hash}.csv"
    density_csv = cache_dir / f"{recording}_density_entry_exit_{geo_hash}.csv"
    boundary_csv = link_boundary_csv(cache_dir, recording, geo_hash)
    geometry = corridor_geometry(cells_csv, nodes_csv, links)
    observed, observed_cells = observations(density_csv, boundary_csv, links, geometry, step_s, origin_s)
    if not observed:
        raise ValueError(f"No complete {step_s} s intervals in {density_csv}")
    step = _tick(step_s)

    with (out / "boundaries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["link_id", "boundary_id", "role", "lat", "lon", "link_length_m",
                         "n_cells", "last_cell_length_m", "link_end_to_intersection_m"])
        for link in links:
            item = geometry[link]
            writer.writerow([link, item["boundary_id"], "downstream link exit (departure from the link)",
                             item["boundary_lat"], item["boundary_lon"], item["link_length_m"],
                             len(item["cell_lengths_m"]), item["cell_lengths_m"][-1], item["boundary_offset_m"]])

    with (out / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OBS_FIELDS)
        writer.writeheader()
        for (link, start), values in sorted(observed.items()):
            writer.writerow({"recording": recording, "link_id": link,
                             "interval_start_s": _seconds(start), "interval_end_s": _seconds(start + step),
                             "boundary_id": geometry[link]["boundary_id"],
                             "link_length_m": repr(geometry[link]["link_length_m"]),
                             "observed_link_vehicles": repr(values["vehicles"]),
                             "observed_boundary_count": repr(values["count"])})

    provenance = {
        "recording": recording, "links": list(links), "step_s": step_s, "grid_origin_s": origin_s,
        "interval": "[start, start + step); occupancy at interval end; departures from the link during the interval",
        "observation_source": {"path": str(density_csv), "sha256": _sha256(density_csv)},
        "departure_source": {"path": str(boundary_csv), "sha256": _sha256(boundary_csv)},
        "geometry_source": {"cells": str(cells_csv), "intersections": str(nodes_csv)},
        "observed_intervals": len(observed),
        "first_start_s": min(start for _, start in observed) / TICKS_PER_S,
        "last_end_s": (max(start for _, start in observed) + step) / TICKS_PER_S,
        "models": {},
    }
    reference_settings = None
    for model, model_dir in MODEL_DIRS.items():
        path = _result_file(cache_dir, model_dir, recording, geo_hash, model_hashes[model])
        metadata_path = Path(str(path) + ".version.json")
        if not metadata_path.exists():
            raise ValueError(f"{metadata_path} is missing; rerun {model_dir} to record its settings")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        settings = metadata.get("settings")
        if settings is None:
            raise ValueError(f"{metadata_path} has no run settings")
        if settings["recording"] != recording or settings["geo_hash"] != geo_hash:
            raise ValueError(f"{metadata_path} describes another recording or geometry")
        if signal_version is not None and not str(metadata.get("result_cache_version", "")).endswith(":" + signal_version):
            raise ValueError(f"{metadata_path} was run with signal inputs {metadata.get('result_cache_version')!r}, "
                             f"not {signal_version}; rerun {model_dir}")
        dt_s = float(settings["dt_seconds"])
        if abs(dt_s - step_s) > 1e-9:
            raise ValueError(f"{model_dir} time step {dt_s} s differs from the evaluation step {step_s} s")
        if reference_settings is None:
            reference_settings = settings
        rows = json.loads(path.read_text(encoding="utf-8"))
        written, seen = 0, set()
        max_vehicle_echo, max_count_echo = 0.0, 0.0
        with (out / f"{model}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=PRED_FIELDS)
            writer.writeheader()
            for row in rows:
                link = int(row["link_id"])
                start = _tick(float(row["trajectory_time"]))
                key = (link, start)
                if key not in observed:
                    continue
                if key in seen:
                    raise ValueError(f"Duplicate {model_dir} result for link {link}, t={start / TICKS_PER_S}")
                seen.add(key)
                lengths, vehicles, count, echoed_vehicles, echoed_count = _model_values(model, row, geometry[link], dt_s)
                obs = observed[key]
                max_vehicle_echo = max(max_vehicle_echo, abs(echoed_vehicles - obs["vehicles"]))
                max_count_echo = max(max_count_echo, abs(echoed_count - obs["count"]))
                truths = observed_cells[key] if model in CELL_MODELS else [obs["vehicles"]]
                label = f"{model_dir} link {link} t={start / TICKS_PER_S}"
                count = _nonnegative(count, label + " boundary count")
                for index, (length, value, truth) in enumerate(zip(lengths, vehicles, truths), 1):
                    writer.writerow({
                        "recording": recording, "link_id": link,
                        "interval_start_s": _seconds(start), "interval_end_s": _seconds(start + step),
                        "boundary_id": geometry[link]["boundary_id"],
                        "cell_id": index if model in CELL_MODELS else "link",
                        "cell_length_m": repr(length),
                        "predicted_cell_vehicles": repr(_nonnegative(value, label + " vehicles")),
                        "predicted_boundary_count": repr(count) if index == len(lengths) else "",
                        "observed_cell_vehicles": repr(truth),
                    })
                written += 1
        if max(max_vehicle_echo, max_count_echo) > echo_tolerance:
            raise ValueError(f"{model_dir} result echoes observations that differ from {density_csv} "
                             f"(vehicles {max_vehicle_echo:.3g}, count {max_count_echo:.3g})")
        provenance["models"][model] = {
            "result_file": str(path), "result_sha256": _sha256(path), "rows_on_grid": written,
            "missing_intervals": len(observed) - written,
            "max_abs_echo_difference_vehicles": max_vehicle_echo,
            "max_abs_echo_difference_count": max_count_echo,
            "settings": settings, "model_runtime_seconds": metadata.get("model_runtime_seconds"),
        }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    write_manifest(output_dir)
    return provenance


def write_manifest(output_dir):
    """Write ``manifest.json`` for every exported recording under ``output_dir``."""
    output_dir = Path(output_dir)
    recordings = []
    for provenance_path in sorted(output_dir.glob("*/provenance.json")):
        recording = json.loads(provenance_path.read_text(encoding="utf-8"))["recording"]
        folder = provenance_path.parent.name
        recordings.append({"id": recording, "observations": f"{folder}/observations.csv",
                           "models": {model: f"{folder}/{model}.csv" for model in MODEL_DIRS}})
    (output_dir / "manifest.json").write_text(json.dumps({"recordings": recordings}, indent=2), encoding="utf-8")
    return output_dir / "manifest.json"


def _model_hash(text):
    model, _, value = text.partition("=")
    if model not in MODEL_DIRS or not value:
        raise argparse.ArgumentTypeError(f"Expected MODEL=HASH with MODEL in {sorted(MODEL_DIRS)}")
    return model, value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="For example d1_20181029_0800_0830")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--geo-hash", default=GEO_HASH)
    parser.add_argument("--parameter-hash", help="Result cache hash used for every model unless overridden")
    parser.add_argument("--model-hash", action="append", type=_model_hash, default=[],
                        help="Per-model override, e.g. ctm=<hash>; repeat for several models")
    parser.add_argument("--links", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--step", type=float, default=5.0, help="Interval length in seconds (must equal the model step)")
    parser.add_argument("--origin", type=float, default=0.0, help="Grid origin on the recording clock, in seconds")
    parser.add_argument("--intersections", default="traffic_lights.csv")
    parser.add_argument("--signal-version", default="signal_v4",
                        help="Signal inputs the model results must have used (signal_v4: approach rule)")
    args = parser.parse_args()
    provenance = export_recording(args.recording, args.output_dir, args.cache_dir, args.geo_hash,
                                  args.parameter_hash, dict(args.model_hash), args.links,
                                  args.step, args.origin, args.intersections,
                                  signal_version=args.signal_version)
    print(f"Exported {provenance['observed_intervals']} observed intervals for {args.recording}; "
          + ", ".join(f"{model}: {info['rows_on_grid']}" for model, info in provenance["models"].items()))


if __name__ == "__main__":
    main()
