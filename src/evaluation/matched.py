"""Score five traffic models on identical recording/link/interval/boundary rows.

Input files use counts, not rates: see src/evaluation/README.md.  In particular,
legacy LTM ``k`` and ``q`` outputs are not accepted as cell occupancies and
downstream interval counts. ``export_matched.py`` writes these inputs from the
preprocessing artifacts and model caches.

Observation intervals must not overlap within a recording, link, and boundary.
The primary pooled result gives each recording equal weight
(``pooled_equal_recording``); ``pooled_row_weighted`` gives each matched row
equal weight and is the sensitivity check.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


MODELS = ("ctm", "pq", "sq", "ltm", "pw")
KEY_FIELDS = ("recording", "link_id", "interval_start_s", "interval_end_s", "boundary_id")
OBS_FIELDS = (*KEY_FIELDS, "link_length_m", "observed_link_vehicles", "observed_boundary_count")
PRED_FIELDS = (*KEY_FIELDS, "cell_id", "cell_length_m", "predicted_cell_vehicles", "predicted_boundary_count")


def _number(value, label, *, positive=False):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError) as exc:
        raise ValueError(f"{label}: invalid number {value!r}") from exc
    if not number.is_finite() or (number <= 0 if positive else number < 0):
        raise ValueError(f"{label}: expected {'positive' if positive else 'nonnegative'} finite number")
    return number


def _key(row, recording, label):
    if row["recording"] != recording:
        raise ValueError(f"{label}: recording {row['recording']!r} differs from manifest {recording!r}")
    link = row["link_id"].strip()
    boundary = row["boundary_id"].strip()
    if not link or not boundary:
        raise ValueError(f"{label}: blank link_id or boundary_id")
    start = _number(row["interval_start_s"], f"{label} start")
    end = _number(row["interval_end_s"], f"{label} end")
    if end <= start:
        raise ValueError(f"{label}: interval end must exceed start")
    return (recording, link, start, end, boundary)


def _rows(path, fields):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            yield line, row


def _path(base, name):
    path = Path(name)
    return path if path.is_absolute() else base / path


def _close(a, b):
    return abs(a - b) <= max(Decimal("0.000001"), max(abs(a), abs(b)) * Decimal("0.000001"))


def _reject_overlap(observations, path):
    """Primary-comparison intervals must not overlap within a recording, link, and boundary."""
    series = defaultdict(list)
    for recording, link, start, end, boundary in observations:
        series[(recording, link, boundary)].append((start, end))
    for key, intervals in series.items():
        intervals.sort()
        for (_, previous_end), (start, _) in zip(intervals, intervals[1:]):
            if start < previous_end:
                raise ValueError(f"{path}: overlapping intervals for {key} at {start} s; "
                                 "the primary comparison needs non-overlapping intervals")


def _load_observations(path, recording):
    observations = {}
    link_lengths = {}
    for line, row in _rows(path, OBS_FIELDS):
        label = f"{path}:{line}"
        key = _key(row, recording, label)
        if key in observations:
            raise ValueError(f"{label}: duplicate observation key {key}")
        length = _number(row["link_length_m"], f"{label} link length", positive=True)
        previous = link_lengths.setdefault(key[:2], length)
        if not _close(previous, length):
            raise ValueError(f"{label}: link length changes within recording")
        observations[key] = {
            "length": length,
            "vehicles": _number(row["observed_link_vehicles"], f"{label} link vehicles"),
            "count": _number(row["observed_boundary_count"], f"{label} boundary count"),
        }
    _reject_overlap(observations, path)
    return observations


def _load_predictions(path, recording, observations):
    grouped = defaultdict(dict)
    geometry = {}
    for line, row in _rows(path, PRED_FIELDS):
        label = f"{path}:{line}"
        key = _key(row, recording, label)
        cell = row["cell_id"].strip()
        if not cell or cell in grouped[key]:
            raise ValueError(f"{label}: blank or duplicate cell_id for {key}")
        length = _number(row["cell_length_m"], f"{label} cell length", positive=True)
        vehicles = _number(row["predicted_cell_vehicles"], f"{label} predicted vehicles")
        raw_count = row["predicted_boundary_count"].strip()
        count = None if raw_count == "" else _number(raw_count, f"{label} predicted count")
        raw_cell_truth = row.get("observed_cell_vehicles", "").strip()
        cell_truth = None if raw_cell_truth == "" else _number(raw_cell_truth, f"{label} observed cell vehicles")
        grouped[key][cell] = (length, vehicles, count, cell_truth)

    predictions = {}
    for key, cells in grouped.items():
        counts = [record[2] for record in cells.values() if record[2] is not None]
        if len(counts) != 1:
            raise ValueError(f"{path}: {key} needs exactly one boundary count, found {len(counts)}")
        signature = {cell: record[0] for cell, record in cells.items()}
        geometry_key = key[:2] + key[4:]
        previous = geometry.setdefault(geometry_key, signature)
        if previous.keys() != signature.keys() or any(not _close(previous[cell], length) for cell, length in signature.items()):
            raise ValueError(f"{path}: cell partition changes within {geometry_key}")
        if key in observations:
            obs = observations[key]
            if not _close(sum(signature.values()), obs["length"]):
                raise ValueError(f"{path}: cell lengths do not sum to link length for {key}")
            truths = [record[3] for record in cells.values()]
            if any(value is not None for value in truths):
                if any(value is None for value in truths):
                    raise ValueError(f"{path}: incomplete cell truth for {key}")
                if not _close(sum(truths), obs["vehicles"]):
                    raise ValueError(f"{path}: observed cell occupancies do not sum to observed link vehicles for {key}")
        predictions[key] = {"vehicles": sum(record[1] for record in cells.values()), "count": counts[0], "cells": cells}
    return predictions


def _write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _metric_rows(matched, observations, predictions):
    n = len(matched)
    per_recording = defaultdict(int)
    for key in matched:
        per_recording[key[0]] += 1
    for key in sorted(matched):
        obs = observations[key]
        duration = key[3] - key[2]
        row = dict(zip(KEY_FIELDS, key))
        row.update({
            "link_length_m": obs["length"],
            "row_weight": Decimal(1) / n,
            "equal_recording_weight": Decimal(1) / (len(per_recording) * per_recording[key[0]]),
            "observed_link_vehicles": obs["vehicles"],
            "observed_boundary_count": obs["count"],
            "observed_density_veh_km": obs["vehicles"] * 1000 / obs["length"],
            "observed_flow_veh_h": obs["count"] * 3600 / duration,
        })
        for model in MODELS:
            pred = predictions[model][key]
            row[f"{model}_link_vehicles"] = pred["vehicles"]
            row[f"{model}_boundary_count"] = pred["count"]
            row[f"{model}_density_veh_km"] = pred["vehicles"] * 1000 / obs["length"]
            row[f"{model}_flow_veh_h"] = pred["count"] * 3600 / duration
        yield row


METRICS = ("density_veh_km", "flow_veh_h")
SCORE_FIELDS = ("scope", "group", "weighting", "model", "metric", "n", "n_recordings",
                "weight_fraction", "mae", "rmse")


def _score(rows, scope, group, total, weighting="row"):
    """MAE and RMSE over ``rows``.

    ``weighting="row"`` gives every row the same weight. ``"equal_recording"``
    gives each recording present in ``rows`` the same total weight, so MAE is
    the mean of recording MAEs and RMSE is the root of the mean recording MSE.
    """
    counts = defaultdict(int)
    for row in rows:
        counts[row["recording"]] += 1
    if weighting == "row":
        weights = [1 / len(rows)] * len(rows)
    elif weighting == "equal_recording":
        weights = [1 / (len(counts) * counts[row["recording"]]) for row in rows]
    else:
        raise ValueError(f"Unknown weighting {weighting}")
    result = []
    for model in MODELS:
        for metric in METRICS:
            errors = [float(row[f"{model}_{metric}"] - row[f"observed_{metric}"]) for row in rows]
            result.append({"scope": scope, "group": group, "weighting": weighting,
                           "model": model, "metric": metric,
                           "n": len(errors), "n_recordings": len(counts),
                           "weight_fraction": len(errors) / total,
                           "mae": sum(w * abs(e) for w, e in zip(weights, errors)),
                           "rmse": math.sqrt(sum(w * e * e for w, e in zip(weights, errors)))})
    return result


def _scores(rows, recordings):
    """Per-recording, per-recording-link, and two pooled weightings (overall and by link)."""
    total = len(rows)
    by_recording = defaultdict(list)
    by_link = defaultdict(list)
    by_recording_link = defaultdict(list)
    for row in rows:
        by_recording[row["recording"]].append(row)
        by_link[row["link_id"]].append(row)
        by_recording_link[(row["recording"], row["link_id"])].append(row)
    scores = _score(rows, "pooled_equal_recording", "ALL", total, "equal_recording")
    for link, subset in sorted(by_link.items()):
        scores.extend(_score(subset, "pooled_equal_recording_link", link, total, "equal_recording"))
    scores.extend(_score(rows, "pooled_row_weighted", "ALL", total))
    for link, subset in sorted(by_link.items()):
        scores.extend(_score(subset, "pooled_row_weighted_link", link, total))
    for recording in sorted(recordings):
        if by_recording[recording]:
            scores.extend(_score(by_recording[recording], "recording", recording, total))
    for (recording, link), subset in sorted(by_recording_link.items()):
        scores.extend(_score(subset, "recording_link", f"{recording}|{link}", total))
    return scores


def evaluate(manifest_path, output_dir):
    """Read standardized inputs and write matched comparison and separate cell files."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("recordings")
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest needs a nonempty recordings list")
    observations = {}
    predictions = {model: {} for model in MODELS}
    seen_recordings = set()
    for entry in entries:
        recording = entry["id"]
        if not isinstance(recording, str) or not recording or recording in seen_recordings:
            raise ValueError("recording IDs must be nonempty and unique")
        seen_recordings.add(recording)
        if set(entry["models"]) != set(MODELS):
            raise ValueError(f"{recording}: provide exactly {MODELS}")
        obs = _load_observations(_path(manifest_path.parent, entry["observations"]), recording)
        if not obs:
            raise ValueError(f"{recording}: no observations")
        observations.update(obs)
        for model in MODELS:
            predictions[model].update(_load_predictions(_path(manifest_path.parent, entry["models"][model]), recording, obs))

    matched = set(observations).intersection(*(set(predictions[model]) for model in MODELS))
    if not matched:
        raise ValueError("no rows are common to observations and all five models")
    rows = list(_metric_rows(matched, observations, predictions))
    scores = _scores(rows, seen_recordings)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["recording"], row["link_id"])].append(row)
    weights = []
    for (recording, link), subset in sorted(groups.items()):
        weights.append({"recording": recording, "link_id": link, "n": len(subset),
                        "row_weight_fraction": len(subset) / len(rows),
                        "equal_recording_weight_fraction": float(sum(row["equal_recording_weight"] for row in subset))})

    diagnostics = []
    for source, source_keys in [("observations", set(observations)), *[(model, set(predictions[model])) for model in MODELS]]:
        diagnostics.append({"source": source, "available_rows": len(source_keys), "matched_rows": len(matched),
                            "excluded_rows": len(source_keys - matched),
                            "rows_absent_from_observations": len(source_keys - set(observations))})
    link_coverage = []
    for recording, link in sorted({key[:2] for key in observations}):
        observed_keys = {key for key in observations if key[:2] == (recording, link)}
        entry = {"recording": recording, "link_id": link, "observed_rows": len(observed_keys),
                 "matched_rows": len(observed_keys & matched)}
        for model in MODELS:
            entry[f"{model}_missing_rows"] = len(observed_keys - set(predictions[model]))
        link_coverage.append(entry)

    cell_rows = []
    for key in sorted(matched):
        for model in MODELS:
            for cell, (length, vehicles, _, truth) in predictions[model][key]["cells"].items():
                if truth is None:
                    continue
                cell_rows.append({**dict(zip(KEY_FIELDS, key)), "model": model, "cell_id": cell,
                                  "cell_length_m": length, "observed_density_veh_km": truth * 1000 / length,
                                  "predicted_density_veh_km": vehicles * 1000 / length})
    cell_scores = []
    for model in MODELS:
        per_recording = []
        for recording in sorted(seen_recordings):
            subset = [row for row in cell_rows if row["model"] == model and row["recording"] == recording]
            if subset:
                errors = [float(row["predicted_density_veh_km"] - row["observed_density_veh_km"]) for row in subset]
                per_recording.append({"recording": recording, "model": model, "n_cells": len(errors),
                                      "mae_veh_km": sum(abs(e) for e in errors) / len(errors),
                                      "rmse_veh_km": math.sqrt(sum(e * e for e in errors) / len(errors))})
        cell_scores.extend(per_recording)
        if len(per_recording) > 1:
            cell_scores.append({"recording": "POOLED_EQUAL_RECORDING", "model": model,
                                "n_cells": sum(row["n_cells"] for row in per_recording),
                                "mae_veh_km": sum(row["mae_veh_km"] for row in per_recording) / len(per_recording),
                                "rmse_veh_km": math.sqrt(sum(row["rmse_veh_km"] ** 2 for row in per_recording) / len(per_recording))})

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "matched_evaluation.csv", [*KEY_FIELDS, "link_length_m", "row_weight", "equal_recording_weight",
                "observed_link_vehicles", "observed_boundary_count", "observed_density_veh_km", "observed_flow_veh_h",
                *[f"{m}_{metric}" for m in MODELS for metric in ("link_vehicles", "boundary_count", "density_veh_km", "flow_veh_h")]], rows)
    _write_csv(output_dir / "scores.csv", SCORE_FIELDS, scores)
    _write_csv(output_dir / "weights.csv", ["recording", "link_id", "n", "row_weight_fraction",
                                            "equal_recording_weight_fraction"], weights)
    _write_csv(output_dir / "coverage.csv", ["source", "available_rows", "matched_rows", "excluded_rows", "rows_absent_from_observations"], diagnostics)
    _write_csv(output_dir / "coverage_by_link.csv", ["recording", "link_id", "observed_rows", "matched_rows",
                                                     *[f"{m}_missing_rows" for m in MODELS]], link_coverage)
    _write_csv(output_dir / "cell_analysis.csv", [*KEY_FIELDS, "model", "cell_id", "cell_length_m", "observed_density_veh_km", "predicted_density_veh_km"], cell_rows)
    _write_csv(output_dir / "cell_scores.csv", ["recording", "model", "n_cells", "mae_veh_km", "rmse_veh_km"], cell_scores)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(f"Scored {evaluate(args.manifest, args.output_dir)} matched rows")


if __name__ == "__main__":
    main()
