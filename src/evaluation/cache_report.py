"""Match five model result caches on link and five-second interval."""

import argparse
import csv
import glob
import json
import math
from pathlib import Path


MODELS = ("CTM", "PointQueue", "SpatialQueue", "LTM", "PW")


def _result_file(cache_dir, model, recording, parameter_hash=None, geo_hash=None):
    prefix = f"{recording}_{geo_hash}_" if geo_hash else f"{recording}_"
    matches = [Path(path) for path in glob.glob(str(Path(cache_dir) / model / f"{prefix}*.json"))
               if not path.endswith(".version.json")]
    if parameter_hash is not None:
        matches = [path for path in matches if path.stem.endswith("_" + parameter_hash)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {model} cache for {recording}, geometry {geo_hash}, and parameter hash "
                         f"{parameter_hash}, found {len(matches)}")
    return matches[0]


def _last_outflow(row):
    rates = row["actual_outflow"]
    return float(rates[max(rates, key=lambda cell: float(cell))])


def _extract(model, row):
    if model == "CTM":
        lengths = row["cell_lengths_m"]
        length = sum(lengths)
        actual = sum(row["next_occupancy"])
        predicted = sum(row["new_occupancy"])
        flow = row["new_outflow"][-1]
        dt_seconds = float(row["dt_seconds"])
    elif model == "PW":
        lengths = row["cell_lengths"]
        length = sum(lengths)
        actual = sum(k * dx for k, dx in zip(row["next_densities"], lengths))
        predicted = sum(k * dx for k, dx in zip(row["new_densities"], lengths))
        flow = row["outflow"][-1]
        dt_seconds = None
    elif model == "LTM":
        length = row["link_length_m"]
        actual = row["next_occupancy"]
        predicted = row["new_occupancy"]
        flow = row["new_outflow"]
        dt_seconds = None
    else:
        length = None
        actual = row["next_occupancy"]
        predicted = row["new_occupancy"]
        flow = row["new_outflow"]
        dt_seconds = None
    values = (actual, predicted, flow, _last_outflow(row))
    if any(not math.isfinite(value) or value < -1e-8 for value in values):
        raise ValueError(f"{model} has invalid measurement at link {row['link_id']}, t={row['trajectory_time']}")
    return tuple(max(0.0, float(value)) for value in values) + (length, dt_seconds)


def _load(cache_dir, model, recording, parameter_hash=None, geo_hash=None):
    path = _result_file(cache_dir, model, recording, parameter_hash, geo_hash)
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    rows = {}
    for row in data:
        key = (int(row["link_id"]), round(float(row["trajectory_time"]), 2))
        if key in rows:
            raise ValueError(f"Duplicate {model} result for {key}")
        rows[key] = _extract(model, row)
    return rows, path


def _score(errors):
    return sum(map(abs, errors)) / len(errors), math.sqrt(sum(error ** 2 for error in errors) / len(errors))


def evaluate(cache_dir, recording, output_dir, parameter_hash=None, include_links=None, geo_hash=None):
    models = {}
    sources = {}
    run_metadata = {}
    for model in MODELS:
        models[model], sources[model] = _load(cache_dir, model, recording, parameter_hash, geo_hash)
        metadata_path = Path(str(sources[model]) + ".version.json")
        if metadata_path.exists():
            with metadata_path.open(encoding="utf-8") as stream:
                run_metadata[model] = json.load(stream)
    settings = [metadata["settings"] for metadata in run_metadata.values() if "settings" in metadata]
    if settings:
        for other in settings[1:]:
            for field in ("recording", "geo_hash", "parameter_hash", "dt_seconds"):
                if other[field] != settings[0][field]:
                    raise ValueError(f"Run setting {field} differs across models")
    common = sorted(set.intersection(*(set(rows) for rows in models.values())))
    if include_links is not None:
        include_links = set(include_links)
        if not include_links:
            raise ValueError("At least one link must be selected")
        available_links = {link for link, _ in common}
        if not include_links <= available_links:
            raise ValueError(f"Selected links absent from matched results: {sorted(include_links - available_links)}")
        common = [(link, time) for link, time in common if link in include_links]
    if not common:
        raise ValueError("No link/time intervals common to all five model caches")
    # The preprocessing derives an exit when a vehicle enters a subsequent
    # cell. At the corridor's terminal link there is no subsequent boundary;
    # if it has no recorded exits, zero means unobserved rather than no flow.
    terminal_link = max(link for link, _ in common)
    unobserved_flow_links = (
        {terminal_link}
        if not any(models["CTM"][(link, time)][3] > 0 for link, time in common if link == terminal_link)
        else set()
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["recording", "link_id", "interval_start_s", "interval_end_s", "link_length_m",
                  "downstream_flow_observed",
                  "observed_vehicles", "observed_downstream_flow_veh_h",
                  *[f"{model}_{field}" for model in MODELS for field in ("vehicles", "downstream_flow_veh_h")]]
    errors = {model: {"density_veh_km": [], "downstream_flow_veh_h": []} for model in MODELS}
    with (output_dir / "matched_five_models.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for link, time in common:
            ctm = models["CTM"][(link, time)]
            length = ctm[4]
            if length is None or length <= 0:
                raise ValueError(f"Invalid CTM length for {(link, time)}")
            row = {"recording": recording, "link_id": link, "interval_start_s": time,
                   "interval_end_s": round(time + ctm[5], 2), "link_length_m": length,
                   "downstream_flow_observed": link not in unobserved_flow_links,
                   "observed_vehicles": ctm[0],
                   "observed_downstream_flow_veh_h": ctm[3] if link not in unobserved_flow_links else ""}
            for model in MODELS:
                actual, predicted, flow, true_flow, model_length, _ = models[model][(link, time)]
                if abs(actual - ctm[0]) > 1e-5 or abs(true_flow - ctm[3]) > 1e-5:
                    raise ValueError(f"Observation mismatch between CTM and {model} at {(link, time)}")
                if model_length is not None and abs(model_length - length) > 1e-4:
                    raise ValueError(f"Geometry mismatch between CTM and {model} at {(link, time)}")
                row[f"{model}_vehicles"] = predicted
                row[f"{model}_downstream_flow_veh_h"] = flow
                errors[model]["density_veh_km"].append((predicted - actual) * 1000 / length)
                if link not in unobserved_flow_links:
                    errors[model]["downstream_flow_veh_h"].append(flow - true_flow)
            writer.writerow(row)
    with (output_dir / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["recording", "model", "metric", "n", "mae", "rmse"])
        writer.writeheader()
        for model in MODELS:
            for metric, values in errors[model].items():
                if not values:
                    continue
                mae, rmse = _score(values)
                writer.writerow({"recording": recording, "model": model, "metric": metric,
                                 "n": len(values), "mae": mae, "rmse": rmse})
    with (output_dir / "coverage.json").open("w", encoding="utf-8") as stream:
        json.dump({"recording": recording, "matched_rows": len(common),
                   "included_links": sorted({link for link, _ in common}),
                   "unobserved_downstream_flow_links": sorted(unobserved_flow_links),
                   "flow_scored_rows": len(errors["CTM"]["downstream_flow_veh_h"]),
                   "available_rows": {model: len(rows) for model, rows in models.items()},
                   "source_files": {model: str(path) for model, path in sources.items()},
                   "run_metadata": run_metadata,
                   "protocol": "All five models use link occupancy at t+dt and downstream flow over the same interval; inputs remain observation-conditioned."},
                  stream, indent=2)
    return len(common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", help="For example d1_20181029_0800_0830")
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--output-dir", default=".cache/evaluation")
    parser.add_argument("--parameter-hash", default=None,
                        help="Select a parameter set when multiple result caches exist")
    parser.add_argument("--links", nargs="+", type=int, default=None,
                        help="Restrict the primary comparison to these corridor links (for the manuscript: 1 2 3 4)")
    parser.add_argument("--geo-hash", default=None, help="Corridor geometry of the result caches")
    arguments = parser.parse_args()
    print(f"Matched {evaluate(arguments.cache_dir, arguments.recording, arguments.output_dir, arguments.parameter_hash, arguments.links, arguments.geo_hash)} rows")


if __name__ == "__main__":
    main()
