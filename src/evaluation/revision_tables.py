"""Summary tables for the revision that combine outputs of several pipeline steps.

``calibration-summary`` (Table C): for each model and calibration recording,
the selected parameters, the tied ranges, the training scores, and the scores
on the other recording.

``cell-positions``: CTM's mean absolute cell error, in vehicles, in the first,
interior, and last cells of each link (supports the Section 4.6 text).

``legacy-pooled``: row-weighted pooled MAE of the legacy diagnostic, which
scores overlapping 5-s windows that start every 0.04 s (``cache_report``).

``error-identity``: with the inflow observed and observations that conserve
vehicles, a model's link-count error at t + dt equals minus its departure
error unless it admits fewer vehicles than observed. For each model, the
number of rows in which the identity holds and in which the model cut the
inflow (rows whose previous interval is matched, so that the observed count
at t is known).

``stops``: for each recording and link, how many through vehicles stopped
(speed below the red threshold of the stop-line inference, 0.5 km/h) in the
link's last cell, from the through-traffic preprocessing files.

``correction-ladder``: the scores of the same design before and after a
sequence of corrections (each folder holds ``matched/matched_evaluation.csv``),
one row per step, metric, and model: MAE per recording and pooled with equal
recording weights, the pooled MAE in vehicles (vehicles on the link for
density, departures per interval for flow), which does not depend on the
measured link lengths, the change from the previous step, and the number of
rows in which the prediction or the observation changed.

Usage::

    python -m src.evaluation.revision_tables calibration-summary --calibration-dir P/calibration \\
        --cross-dir P/cross_calibrated --output OUT.csv
    python -m src.evaluation.revision_tables cell-positions P/cross_calibrated/matched/cell_analysis.csv --output OUT.csv
    python -m src.evaluation.revision_tables legacy-pooled DIR/rec1/matched_five_models.csv DIR/rec2/... --output OUT.csv
    python -m src.evaluation.revision_tables error-identity P/cross_calibrated/matched/matched_evaluation.csv --output OUT.csv
    python -m src.evaluation.revision_tables stops .cache/REC1_fully_process_vehicles_GEO.csv ... --output OUT.csv
    python -m src.evaluation.revision_tables correction-ladder "before=DIR1" "after=DIR2" --output OUT.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.grid_calibration import AXES, CALIBRATED, NAMES

LABELS = {"ctm": "CTM", "pq": "PQ", "sq": "SQ", "ltm": "LTM"}
LEGACY_MODELS = {"CTM": "CTM", "PointQueue": "PQ", "SpatialQueue": "SQ", "LTM": "LTM", "PW": "PW"}


def calibration_summary(calibration_dir, cross_dir):
    calibration_dir, cross_dir = Path(calibration_dir), Path(cross_dir)
    parameters = json.loads((cross_dir / "export" / "parameters.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(cross_dir / "tables" / "link_scores.csv")
    rows = []
    trainings = sorted({plan[model]["calibrated_on"] for plan in parameters["recordings"].values()
                        for model in CALIBRATED})
    for training in trainings:
        report = json.loads((calibration_dir / training / "calibration.json").read_text(encoding="utf-8"))
        scored = [recording for recording, plan in parameters["recordings"].items()
                  if plan["ctm"]["calibrated_on"] == training]
        if len(scored) != 1:
            raise ValueError(f"Expected one recording scored with parameters from {training}, found {scored}")
        scored = scored[0]
        ties = parameters["tie_sensitivity"][scored]
        for model in CALIBRATED:
            info = report["models"][model]
            selected = info["selected"]
            used = {NAMES[axis] for axis in AXES[model]}
            row = {"model": LABELS[model], "training_recording": training, "evaluated_on": scored}
            for name in NAMES.values():
                row[name] = selected[name] if name in used else "not used"
            for name in NAMES.values():
                low_high = info["selected_tied_ranges"].get(name)
                row[f"tied_range_{name}"] = f"{low_high[0]}-{low_high[1]}" if low_high else ""
            score = lambda metric: float(scores[(scores.metric == metric) & (scores.model == LABELS[model])]
                                         [f"{scored}_mae"].iloc[0])
            tie = ties[model]
            row.update({
                "grid_points": info["grid_points"], "tied_points": info["selected_ties"],
                "training_density_mae_veh_km": selected["density_mae_veh_km"],
                "training_flow_mae_veh_h": selected["flow_mae_veh_h"],
                "training_density_mae_at_baseline": info["reference_scores"]["baseline"]["density_mae_veh_km"],
                "training_density_mae_at_table2": info["reference_scores"]["table2"]["density_mae_veh_km"],
                "held_out_density_mae_veh_km": score("density_veh_km"),
                "held_out_flow_mae_veh_h": score("flow_veh_h"),
                "held_out_density_mae_range_over_tied_points":
                    f"{tie['held_out_density_mae_veh_km_min']:.3f}-{tie['held_out_density_mae_veh_km_max']:.3f}",
                "selected_on_grid_edge": ";".join(info["selected_on_grid_edge"]),
            })
            rows.append(row)
    return pd.DataFrame(rows)


def cell_positions(cell_analysis_csv, model="ctm"):
    cells = pd.read_csv(cell_analysis_csv)
    cells = cells[cells.model == model].copy()
    cells["cell_id"] = cells.cell_id.astype(int)
    cells["error_vehicles"] = ((cells.predicted_density_veh_km - cells.observed_density_veh_km).abs()
                               * cells.cell_length_m / 1000)
    last = cells.groupby(["recording", "link_id"]).cell_id.transform("max")
    cells["position"] = "interior"
    cells.loc[cells.cell_id == 1, "position"] = "first"
    cells.loc[(cells.cell_id == last) & (cells.cell_id > 1), "position"] = "last"
    table = (cells.groupby(["recording", "link_id", "position"]).error_vehicles.mean()
             .unstack("position").reindex(columns=["first", "interior", "last"]).reset_index())
    means = table.groupby("recording")[["first", "interior", "last"]].mean().reset_index()
    means["link_id"] = "mean of links 1-4"
    table["link_id"] = table.link_id.astype(str)
    return pd.concat([table, means[table.columns]], ignore_index=True)


def legacy_pooled(paths):
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    density, flow = {}, {}
    flow_rows = frame[frame.downstream_flow_observed.astype(str) == "True"]
    for column, label in LEGACY_MODELS.items():
        density[label] = ((frame[f"{column}_vehicles"] - frame.observed_vehicles).abs()
                          / (frame.link_length_m / 1000)).mean()
        flow[label] = (flow_rows[f"{column}_downstream_flow_veh_h"]
                       - flow_rows.observed_downstream_flow_veh_h).abs().mean()
    return pd.DataFrame([{"metric": "density_veh_km", **density, "n": len(frame)},
                         {"metric": "downstream_flow_veh_h", **flow, "n": len(flow_rows)}])


def error_identity(matched_csv, models=("ctm", "pq", "sq", "ltm", "pw"), tolerance=1e-6):
    frame = pd.read_csv(matched_csv).sort_values(["recording", "link_id", "interval_start_s"])
    groups = frame.groupby(["recording", "link_id"])
    frame["count_at_start"] = groups.observed_link_vehicles.shift()
    gap = groups.interval_start_s.diff() - (frame.interval_end_s - frame.interval_start_s)
    rows = frame[gap.abs() < tolerance].copy()
    observed_inflow = rows.observed_link_vehicles - rows.count_at_start + rows.observed_boundary_count
    out = []
    for model in models:
        count_error = rows[f"{model}_link_vehicles"] - rows.observed_link_vehicles
        departure_error = rows[f"{model}_boundary_count"] - rows.observed_boundary_count
        inflow = rows[f"{model}_link_vehicles"] - rows.count_at_start + rows[f"{model}_boundary_count"]
        holds = (count_error + departure_error).abs() < tolerance
        cut = inflow < observed_inflow - tolerance
        raised = inflow > observed_inflow + tolerance
        out.append({"model": LABELS.get(model, model.upper()), "rows": len(rows), "identity_holds": int(holds.sum()),
                    "share_identity_holds": holds.mean(), "inflow_cut": int(cut.sum()),
                    "inflow_raised": int(raised.sum()), "identity_fails_without_inflow_change": int((~holds & ~cut & ~raised).sum())})
    return pd.DataFrame(out)


def stops(vehicle_csvs, links=(1, 2, 3, 4), threshold_km_h=0.5):
    rows = []
    for path in vehicle_csvs:
        recording = Path(path).name.split("_fully_process_vehicles_")[0]
        frame = pd.read_csv(path, usecols=["track_id", "link_id", "cell_id", "speed"])
        for link in links:
            on_link = frame[frame.link_id == link]
            last = on_link[on_link.cell_id == on_link.cell_id.max()]
            stopped = last[last.speed < threshold_km_h].track_id.nunique()
            vehicles = on_link.track_id.nunique()
            rows.append({"recording": recording, "link_id": link, "last_cell_id": int(on_link.cell_id.max()),
                         "through_vehicles": vehicles, "stopped_in_last_cell": stopped,
                         "share_stopped": stopped / vehicles if vehicles else float("nan"),
                         "threshold_km_h": threshold_km_h})
    return pd.DataFrame(rows)


LADDER_TARGETS = {  # metric: (scored column, vehicle column)
    "density_veh_km": ("density_veh_km", "link_vehicles"),
    "flow_veh_h": ("flow_veh_h", "boundary_count"),
}
LADDER_MODELS = {"ctm": "CTM", "pq": "PQ", "sq": "SQ", "ltm": "LTM", "pw": "PW"}
LADDER_KEY = ["recording", "link_id", "interval_start_s"]


def correction_ladder(steps):
    """Scores of one design at each step of a sequence of corrections.

    Pooled values weight the recordings equally (the mean of the per-recording
    values), as in ``tables/link_scores.csv``. ``prediction_rows_changed`` and
    ``observation_rows_changed`` compare a step with the previous one on the
    same rows; they are empty when the rows differ.
    """
    rows, previous, previous_scores = [], None, {}
    for label, folder in steps:
        matched = pd.read_csv(Path(folder) / "matched" / "matched_evaluation.csv")
        matched = matched.sort_values(LADDER_KEY).reset_index(drop=True)
        recordings = sorted(matched.recording.unique())
        same_rows = previous is not None and previous[LADDER_KEY].equals(matched[LADDER_KEY])
        scores = {}
        for metric, (scored, vehicles) in LADDER_TARGETS.items():
            for model, name in LADDER_MODELS.items():
                error = (matched[f"{model}_{scored}"] - matched[f"observed_{scored}"]).abs()
                vehicle_error = (matched[f"{model}_{vehicles}"] - matched[f"observed_{vehicles}"]).abs()
                by_recording = error.groupby(matched.recording).mean()
                row = {"step": label, "metric": metric, "model": name,
                       **{f"{rec}_mae": by_recording[rec] for rec in recordings},
                       "pooled_equal_recording_mae": by_recording.mean(),
                       "pooled_equal_recording_vehicle_mae": vehicle_error.groupby(matched.recording).mean().mean(),
                       "n": len(matched)}
                scores[metric, name] = row
                if (metric, name) in previous_scores:
                    then = previous_scores[metric, name]
                    row["change_from_previous_step"] = (row["pooled_equal_recording_mae"]
                                                        / then["pooled_equal_recording_mae"] - 1)
                    row["vehicle_change_from_previous_step"] = (row["pooled_equal_recording_vehicle_mae"]
                                                                / then["pooled_equal_recording_vehicle_mae"] - 1)
                if same_rows:
                    for column, kind in ((f"{model}_{vehicles}", "prediction"), (f"observed_{vehicles}", "observation")):
                        row[f"{kind}_rows_changed"] = int((~np.isclose(matched[column], previous[column])).sum())
                rows.append(row)
        previous, previous_scores = matched, scores
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    item = commands.add_parser("calibration-summary")
    item.add_argument("--calibration-dir", required=True)
    item.add_argument("--cross-dir", required=True)
    item.add_argument("--output", required=True)
    item = commands.add_parser("cell-positions")
    item.add_argument("cell_analysis_csv")
    item.add_argument("--output", required=True)
    item = commands.add_parser("legacy-pooled")
    item.add_argument("matched_csvs", nargs="+")
    item.add_argument("--output", required=True)
    item = commands.add_parser("error-identity")
    item.add_argument("matched_csv")
    item.add_argument("--output", required=True)
    item = commands.add_parser("stops")
    item.add_argument("vehicle_csvs", nargs="+")
    item.add_argument("--output", required=True)
    item = commands.add_parser("correction-ladder")
    item.add_argument("steps", nargs="+", help="LABEL=DESIGN_DIR, in order")
    item.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "calibration-summary":
        table = calibration_summary(args.calibration_dir, args.cross_dir)
    elif args.command == "cell-positions":
        table = cell_positions(args.cell_analysis_csv)
    elif args.command == "error-identity":
        table = error_identity(args.matched_csv)
    elif args.command == "stops":
        table = stops(args.vehicle_csvs)
    elif args.command == "legacy-pooled":
        table = legacy_pooled(args.matched_csvs)
    else:
        table = correction_ladder([step.split("=", 1) for step in args.steps])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
