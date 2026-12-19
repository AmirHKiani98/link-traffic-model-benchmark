"""Manuscript tables from one primary matched sample.

Reads the outputs of ``export_matched`` (provenance), ``matched`` (scores,
weights, coverage, cell scores), and ``manuscript_stats`` (paired tests), and
writes:

* ``sample_coverage.csv``: recording, usable interval span, interval starts,
  matched rows per link, exclusions, pooled weights, and parameter hashes.
* ``link_scores.csv``: Tables 6–7 replacement. MAE and RMSE per model for each
  recording and both pooled weightings, with sample sizes.
* ``link_scores_by_link.csv``: the same scores for each link.
* ``rankings.csv``: model order under every metric, statistic, and scope, and
  whether MAE and RMSE agree on the best model.
* ``paired_tests_tables_3_5.csv``: CTM–PQ, CTM–LTM, and CTM–PW tests per link
  and ALL, pooled with equal recording weights, from the same rows, with the
  interval starts, bandwidth, RMSE and MAE differences and their 95% intervals,
  and Holm-adjusted p-values over the tests of the three tables.
* ``resolution_comparison.csv``: link-level versus within-link (cell) density
  errors, to separate target resolution from model accuracy.
* ``within_link.csv``: every model scored on the same observed cells. CTM and
  PW use their own cell values; every model is also scored with its link total
  spread uniformly over the link, and the observed link total spread uniformly
  is the best any link-level model can do. The gap between a model's own cells
  and its uniform spread is what its within-link distribution adds.
* ``model_runtimes_and_settings.csv``: run settings and model runtime per model.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.evaluation.manuscript_stats import holm


MODEL_LABELS = {"ctm": "CTM", "pq": "PQ", "sq": "SQ", "ltm": "LTM", "pw": "PW"}
METRIC_LABELS = {"density_veh_km": "density (veh/km)", "flow_veh_h": "flow (veh/h)"}
TABLE_PAIRS = (("ctm", "pq"), ("ctm", "ltm"), ("ctm", "pw"))
CELL_MODELS = ("ctm", "pw")


def _format_p(value):
    return "< 1e-16" if value < 1e-16 else f"{value:.2g}"


def _ticks(series):
    return (series.astype(float) * 25).round().astype(int)


def within_link(export_dir, matched_csv):
    """Cell density errors on the corridor cells for every model and the observed-total reference.

    ``length_weighted`` weights each cell by its share of the link length, so it
    equals the absolute vehicle misallocation per kilometre of link;
    ``per_cell`` weights every cell equally, as ``matched.py`` does.
    """
    export_dir = Path(export_dir)
    matched = pd.read_csv(matched_csv)
    matched["tick"] = _ticks(matched.interval_start_s)
    keep = ["recording", "link_id", "tick", "link_length_m", "observed_link_vehicles"]
    keep += [f"{model}_link_vehicles" for model in MODEL_LABELS]
    links = matched[keep]
    frames = []
    for recording in sorted(links.recording.unique()):
        cells = None
        for model in CELL_MODELS:
            part = pd.read_csv(export_dir / recording / f"{model}.csv")
            part["tick"] = _ticks(part.interval_start_s)
            part = part[["recording", "link_id", "tick", "cell_id", "cell_length_m", "observed_cell_vehicles",
                         "predicted_cell_vehicles"]].rename(columns={"predicted_cell_vehicles": f"{model}_cell",
                                                                     "cell_length_m": f"{model}_length",
                                                                     "observed_cell_vehicles": f"{model}_observed"})
            cells = part if cells is None else cells.merge(part, on=["recording", "link_id", "tick", "cell_id"],
                                                           how="inner", validate="one_to_one")
        if (cells.ctm_length - cells.pw_length).abs().max() > 1e-6 or \
                (cells.ctm_observed - cells.pw_observed).abs().max() > 1e-9:
            raise ValueError(f"CTM and PW cells differ in {recording}")
        cells = cells.merge(links[links.recording == recording], on=["recording", "link_id", "tick"],
                            how="inner", validate="many_to_one")
        frames.append(cells)
    cells = pd.concat(frames, ignore_index=True)
    share = cells.ctm_length / cells.link_length_m
    predictions = {("ctm", "own cells"): cells.ctm_cell, ("pw", "own cells"): cells.pw_cell}
    for model in MODEL_LABELS:
        predictions[(model, "link total spread uniformly")] = cells[f"{model}_link_vehicles"] * share
    predictions[("observed", "link total spread uniformly")] = cells.observed_link_vehicles * share
    km = cells.ctm_length / 1000
    rows = []
    for (model, prediction), values in predictions.items():
        error = (values - cells.ctm_observed) / km
        frame = pd.DataFrame({"recording": cells.recording, "error": error, "share": share})
        per_recording = {}
        for recording, part in frame.groupby("recording"):
            # Every link interval has total share one, so dividing by its count averages over them.
            intervals = part.share.sum()
            per_recording[recording] = {
                "per_cell_mae": part.error.abs().mean(), "per_cell_mse": (part.error ** 2).mean(),
                "length_weighted_mae": (part.share * part.error.abs()).sum() / intervals,
                "length_weighted_mse": (part.share * part.error ** 2).sum() / intervals,
                "n_cells": len(part), "n_link_intervals": int(round(intervals))}
        scopes = dict(per_recording)
        scopes["POOLED_EQUAL_RECORDING"] = {
            key: (sum(item[key] for item in per_recording.values()) / len(per_recording)
                  if key.endswith(("mae", "mse")) else sum(item[key] for item in per_recording.values()))
            for key in next(iter(per_recording.values()))}
        for scope, item in scopes.items():
            rows.append({"recording": scope, "model": MODEL_LABELS.get(model, "Observed"), "prediction": prediction,
                         "n_link_intervals": item["n_link_intervals"], "n_cells": item["n_cells"],
                         "length_weighted_mae_veh_km": item["length_weighted_mae"],
                         "length_weighted_rmse_veh_km": math.sqrt(item["length_weighted_mse"]),
                         "per_cell_mae_veh_km": item["per_cell_mae"],
                         "per_cell_rmse_veh_km": math.sqrt(item["per_cell_mse"])})
    return pd.DataFrame(rows)


def build(export_dir, matched_dir, paired_tests_csv, output_dir):
    export_dir, matched_dir, output_dir = Path(export_dir), Path(matched_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for path in sorted(export_dir.glob("*/provenance.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        provenance[item["recording"]] = item
    scores = pd.read_csv(matched_dir / "scores.csv")
    weights = pd.read_csv(matched_dir / "weights.csv")
    coverage = pd.read_csv(matched_dir / "coverage_by_link.csv")
    recordings = sorted(weights.recording.unique().tolist())
    if set(recordings) - set(provenance):
        raise ValueError(f"Missing export provenance for {sorted(set(recordings) - set(provenance))}")

    samples = []
    for recording in recordings:
        item = provenance[recording]
        w = weights[weights.recording == recording]
        c = coverage[coverage.recording == recording]
        row = {"recording": recording, "first_interval_start_s": item["first_start_s"],
               "last_interval_end_s": item["last_end_s"], "interval_s": item["step_s"],
               "grid_origin_s": item["grid_origin_s"], "observed_link_intervals": int(c.observed_rows.sum()),
               "matched_link_intervals": int(w.n.sum()),
               "excluded_link_intervals": int(c.observed_rows.sum() - c.matched_rows.sum()),
               "row_weight_fraction": float(w.row_weight_fraction.sum()),
               "equal_recording_weight_fraction": float(w.equal_recording_weight_fraction.sum())}
        for _, link_row in w.iterrows():
            row[f"matched_link_{link_row.link_id}"] = int(link_row.n)
        hashes = sorted({info["settings"]["parameter_hash"] for info in item["models"].values()})
        row["parameter_hashes"] = ";".join(hashes)
        row["observation_source_sha256"] = item["observation_source"]["sha256"]
        samples.append(row)
    pd.DataFrame(samples).to_csv(output_dir / "sample_coverage.csv", index=False)

    scope_columns = [("recording", recording) for recording in recordings]
    scope_columns += [("pooled_equal_recording", "ALL"), ("pooled_row_weighted", "ALL")]
    table = []
    for metric in METRIC_LABELS:
        for model in MODEL_LABELS:
            row = {"metric": metric, "model": MODEL_LABELS[model]}
            for scope, group in scope_columns:
                record = scores[(scores.scope == scope) & (scores.group == group) &
                                (scores.model == model) & (scores.metric == metric)].iloc[0]
                name = group if scope == "recording" else scope
                row[f"{name}_mae"] = record.mae
                row[f"{name}_rmse"] = record.rmse
                row[f"{name}_n"] = int(record.n)
            table.append(row)
    pd.DataFrame(table).to_csv(output_dir / "link_scores.csv", index=False)

    by_link = scores[scores.scope.isin(["recording_link", "pooled_equal_recording_link"])].copy()
    by_link["model"] = by_link.model.map(MODEL_LABELS)
    by_link.to_csv(output_dir / "link_scores_by_link.csv", index=False)

    rankings = []
    for (scope, group, metric), part in scores.groupby(["scope", "group", "metric"], sort=False):
        orders = {}
        for statistic in ("mae", "rmse"):
            ordered = part.sort_values([statistic, "model"], kind="stable")
            orders[statistic] = [MODEL_LABELS[model] for model in ordered.model]
            values = ordered[statistic].tolist()
            text = orders[statistic][0]
            for previous, current, label in zip(values, values[1:], orders[statistic][1:]):
                text += (" = " if abs(current - previous) <= 1e-9 * max(1.0, abs(previous)) else " < ") + label
            tied_best = [label for label, value in zip(orders[statistic], values)
                         if abs(value - values[0]) <= 1e-9 * max(1.0, abs(values[0]))]
            rankings.append({"scope": scope, "group": group, "metric": metric, "statistic": statistic,
                             "n": int(part.n.iloc[0]), "order_best_first": text,
                             "best": " = ".join(tied_best)})
        rankings[-1]["mae_and_rmse_agree_on_best"] = orders["mae"][0] == orders["rmse"][0]
        rankings[-2]["mae_and_rmse_agree_on_best"] = orders["mae"][0] == orders["rmse"][0]
    pd.DataFrame(rankings).to_csv(output_dir / "rankings.csv", index=False)

    tests = pd.read_csv(paired_tests_csv)
    pooled_name = "POOLED_EQUAL_RECORDING" if len(recordings) > 1 else recordings[0]
    selected = []
    for a, b in TABLE_PAIRS:
        part = tests[(tests.model_a == a) & (tests.model_b == b) & (tests.recording == pooled_name)]
        for _, record in part.iterrows():
            selected.append({"pair": f"{MODEL_LABELS[a]} vs {MODEL_LABELS[b]}",
                             "target": METRIC_LABELS[record.metric], "link": record.scope,
                             "n_matched_link_intervals": int(record.n_matched_link_intervals),
                             f"rmse_a": record.rmse_a, "rmse_b": record.rmse_b,
                             "mse_difference_a_minus_b": record.mse_difference_a_minus_b,
                             "ci95_low": record.ci95_low, "ci95_high": record.ci95_high,
                             "p_two_sided": _format_p(record.two_sided_normal_p),
                             "favours": MODEL_LABELS.get(record.favours, record.favours),
                             "n_interval_starts": int(record.n_interval_starts),
                             "bandwidth_lags": record.get("bandwidth_lags"),
                             "bandwidth_s": record.get("bandwidth_s"),
                             "standard_error": record.standard_error,
                             "p_value": record.two_sided_normal_p,
                             "rmse_difference_a_minus_b": record.rmse_a - record.rmse_b,
                             "rmse_difference_ci95_low": record.get("rmse_difference_ci95_low"),
                             "rmse_difference_ci95_high": record.get("rmse_difference_ci95_high"),
                             "relative_rmse_difference": record.get("relative_rmse_difference"),
                             "mae_a": record.get("mae_a"), "mae_b": record.get("mae_b"),
                             "mae_difference_a_minus_b": record.get("mae_difference_a_minus_b"),
                             "mae_difference_ci95_low": record.get("mae_difference_ci95_low"),
                             "mae_difference_ci95_high": record.get("mae_difference_ci95_high"),
                             "mae_difference_p": record.get("mae_difference_p")})
    selected = pd.DataFrame(selected)
    if len(selected):
        selected["holm_p_tables_3_5"] = holm(selected.p_value)
    selected.to_csv(output_dir / "paired_tests_tables_3_5.csv", index=False)

    cells = pd.read_csv(matched_dir / "cell_scores.csv")
    resolution = []
    pooled_group = "POOLED_EQUAL_RECORDING" if len(recordings) > 1 else recordings[0]
    for model in MODEL_LABELS:
        link = scores[(scores.scope == ("pooled_equal_recording" if len(recordings) > 1 else "recording")) &
                      (scores.group == ("ALL" if len(recordings) > 1 else recordings[0])) &
                      (scores.model == model) & (scores.metric == "density_veh_km")].iloc[0]
        cell = cells[(cells.model == model) & (cells.recording == pooled_group)]
        resolution.append({"model": MODEL_LABELS[model], "link_density_mae": link.mae, "link_density_rmse": link.rmse,
                           "cell_density_mae": cell.mae_veh_km.iloc[0] if len(cell) else None,
                           "cell_density_rmse": cell.rmse_veh_km.iloc[0] if len(cell) else None,
                           "n_cells": int(cell.n_cells.iloc[0]) if len(cell) else None,
                           "within_link_resolution": model in ("ctm", "pw")})
    pd.DataFrame(resolution).to_csv(output_dir / "resolution_comparison.csv", index=False)
    within_link(export_dir, matched_dir / "matched_evaluation.csv").to_csv(output_dir / "within_link.csv", index=False)

    runtimes = []
    for recording in recordings:
        for model, info in provenance[recording]["models"].items():
            settings = info["settings"]
            runtimes.append({"recording": recording, "model": MODEL_LABELS[model],
                             "parameter_hash": settings["parameter_hash"], "n_tasks": settings["n_tasks"],
                             "n_workers": settings["n_workers"], "model_runtime_s": info["model_runtime_seconds"],
                             "step_s": settings["dt_seconds"],
                             "free_flow_speed_km_h": settings["free_flow_speed_km_h"],
                             "wave_speed_km_h": settings["wave_speed_km_h"],
                             "capacity_veh_h": settings["capacity_veh_h"],
                             "jam_density_veh_km": settings["jam_density_veh_km"],
                             "cell_length_min_m": settings["cell_length_min_m"],
                             "cell_length_max_m": settings["cell_length_max_m"]})
    pd.DataFrame(runtimes).to_csv(output_dir / "model_runtimes_and_settings.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--matched-dir", type=Path, required=True)
    parser.add_argument("--paired-tests", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.export_dir, args.matched_dir, args.paired_tests, args.output_dir)


if __name__ == "__main__":
    main()
