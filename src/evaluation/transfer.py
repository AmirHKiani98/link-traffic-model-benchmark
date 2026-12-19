"""Sample roles, transfer between recordings, and calibration-objective sensitivity.

Builds three tables from the protocol outputs:

- ``sample_roles.csv``: for every recording, its length, vehicle counts, the
  span and number of scored 5-s intervals, the mean observed flow and density
  of the scored rows, and its role in the design;
- ``transfer.csv``: MAE and RMSE of every model on every scored recording,
  with parameters calibrated on the other recording (held-out), on the same
  recording (in-sample), or on a recording never scored with them (external),
  plus the persistence baseline;
- ``objective_sensitivity.csv``: training and held-out scores of the points
  selected by the density objective and by the flow objective.

Usage::

    python -m src.evaluation.transfer --protocol-dir .cache/evaluation/protocol \\
        --recordings d1_20181029_0800_0830 d1_20181030_0830_0900 \\
        --external d1_20181024_0830_0900 \\
        --external-run d1_20181029_0800_0830=DIR --external-run d1_20181030_0830_0900=DIR \\
        --output-dir results/transfer/tables

Each ``DIR`` is the directory that holds the ``matched`` output of
``grid_calibration export --scheme external --source SOURCE``.
"""

import argparse
from pathlib import Path

import pandas as pd
import polars as pl

from src.evaluation import baselines
from src.evaluation.grid_calibration import objective_sensitivity
from src.evaluation.export_matched import GEO_HASH

MODELS = ("CTM", "PQ", "SQ", "LTM", "PW")


def _unique_tracks(path):
    return pl.scan_csv(path).select(pl.col("track_id").n_unique()).collect().item()


def recording_summary(recording, matched, cache_dir=".cache", geo_hash=GEO_HASH):
    """Length, vehicle counts, and scored-row statistics of one recording."""
    cache = Path(cache_dir)
    corridor = pl.scan_csv(cache / f"{recording}_vehicle_on_corridor_{geo_hash}.csv")
    rows = matched[matched.recording == recording]
    if rows.empty:
        raise ValueError(f"No matched rows for {recording}")
    per_link = rows.groupby("link_id").size()
    return {"recording": recording,
            "recording_length_s": corridor.select(pl.col("trajectory_time").max()).collect().item(),
            "vehicles_in_recording": _unique_tracks(cache / f"{recording}_withlinkcell_{geo_hash}.csv"),
            "through_vehicles": _unique_tracks(cache / f"{recording}_fully_process_vehicles_{geo_hash}.csv"),
            "scored_from_s": rows.interval_start_s.min(), "scored_to_s": rows.interval_end_s.max(),
            "intervals_per_link": int(per_link.iloc[0]) if per_link.nunique() == 1 else None,
            "link_intervals": len(rows),
            "mean_flow_veh_h": rows.observed_flow_veh_h.mean(),
            "mean_density_veh_km": rows.observed_density_veh_km.mean()}


def roles(recordings, external):
    """Plain-language role of every recording in the cross-fitted design."""
    a, b = recordings
    text = {a: f"Selects parameters for scoring {b} and {external}; scored with parameters selected on {b}",
            b: f"Selects parameters for scoring {a} and {external}; scored with parameters selected on {a}",
            external: f"External test: scored with parameters selected on {a} and, separately, on {b}; "
                      f"never used for selection"}
    return text


def _recording_scores(scores_csv):
    scores = pd.read_csv(scores_csv)
    scores = scores[scores.scope == "recording"].copy()
    scores["model"] = scores.model.str.upper()
    return scores


def _link_scores(path, recording):
    scores = pd.read_csv(path)
    return {(row.metric, row.model): (row[f"{recording}_mae"], row[f"{recording}_rmse"]) for _, row in scores.iterrows()}


def _persistence(matched, recording, cache_dir, geo_hash, step_s):
    rows = baselines.persistence(matched[matched.recording == recording],
                                 {recording: baselines.boundary_csv(recording, cache_dir, geo_hash)}, step_s)
    scores = baselines.scores(rows).set_index("metric")
    return {metric: (scores.loc[metric, f"{recording}_mae"], scores.loc[metric, f"{recording}_rmse"])
            for metric in scores.index}


def transfer(recordings, external, cross_dir, in_sample_dir, external_runs, cache_dir=".cache",
             geo_hash=GEO_HASH, step_s=5.0):
    """Long table of scores by scored recording, calibration recording, and model."""
    a, b = recordings
    rows = []

    def add(scored, source, design, metric, model, values):
        rows.append({"scored_on": scored, "calibrated_on": source, "design": design, "metric": metric,
                     "model": model, "mae": values[0], "rmse": values[1]})

    cross_matched = pd.read_csv(Path(cross_dir) / "matched" / "matched_evaluation.csv")
    for scored, other in ((a, b), (b, a)):
        held = _link_scores(Path(cross_dir) / "tables" / "link_scores.csv", scored)
        same = _link_scores(Path(in_sample_dir) / "tables" / "link_scores.csv", scored)
        for (metric, model), values in held.items():
            add(scored, other, "held-out", metric, model, values)
            add(scored, scored, "in-sample", metric, model, same[(metric, model)])
        for metric, values in _persistence(cross_matched, scored, cache_dir, geo_hash, step_s).items():
            add(scored, None, "persistence", metric, "Persistence", values)
    external_matched = None
    for source, run_dir in external_runs.items():
        for _, row in _recording_scores(Path(run_dir) / "matched" / "scores.csv").iterrows():
            add(external, source, "external", row.metric, row.model, (row.mae, row.rmse))
        if external_matched is None:
            # Every external run scores the same rows and observations; use the
            # first, as the sample table does.
            external_matched = pd.read_csv(Path(run_dir) / "matched" / "matched_evaluation.csv")
    if external_matched is not None:
        for metric, values in _persistence(external_matched, external, cache_dir, geo_hash, step_s).items():
            add(external, None, "persistence", metric, "Persistence", values)
    return pd.DataFrame(rows)


def build(protocol_dir, recordings, external, external_runs, output_dir, cache_dir=".cache", geo_hash=GEO_HASH,
          step_s=5.0):
    protocol = Path(protocol_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cross_dir, in_sample_dir = protocol / "cross_calibrated", protocol / "in_sample_calibrated"
    cross_matched = pd.read_csv(cross_dir / "matched" / "matched_evaluation.csv")
    external_matched = pd.read_csv(Path(next(iter(external_runs.values()))) / "matched" / "matched_evaluation.csv")
    role = roles(recordings, external)
    samples = [recording_summary(external, external_matched, cache_dir, geo_hash)]
    samples += [recording_summary(recording, cross_matched, cache_dir, geo_hash) for recording in recordings]
    for sample in samples:
        sample["role"] = role[sample["recording"]]
    pd.DataFrame(samples).to_csv(output / "sample_roles.csv", index=False)
    transfer(recordings, external, cross_dir, in_sample_dir, external_runs, cache_dir, geo_hash,
             step_s).to_csv(output / "transfer.csv", index=False)
    a, b = recordings
    objective = objective_sensitivity(protocol / "calibration", a, b) + objective_sensitivity(protocol / "calibration", b, a)
    pd.DataFrame(objective).to_csv(output / "objective_sensitivity.csv", index=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol-dir", required=True)
    parser.add_argument("--recordings", nargs=2, required=True)
    parser.add_argument("--external", required=True)
    parser.add_argument("--external-run", action="append", required=True, metavar="SOURCE=DIR")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--geo-hash", default=GEO_HASH)
    parser.add_argument("--step", type=float, default=5.0)
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.external_run)
    print(build(args.protocol_dir, args.recordings, args.external, runs, args.output_dir, args.cache_dir,
                args.geo_hash, args.step))


if __name__ == "__main__":
    main()
