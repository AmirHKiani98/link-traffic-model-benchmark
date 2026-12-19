"""Persistence baseline on the matched evaluation rows.

Every model predicts the interval [t, t + dt) from the observed state at t. A
persistence prediction uses only that state and earlier observations:

- link vehicles at t + dt = observed link vehicles at t;
- vehicles crossing the downstream boundary during [t, t + dt) = observed
  crossings during [t - dt, t). Where the recording starts less than dt before
  t, the count observed since the start is scaled to dt.

Scores use the rows and pooling of ``matched.py``: pooled MAE is the mean of
the recording MAEs and pooled RMSE the square root of the mean of the recording
MSEs (equal recording weights); the row-weighted pool weights every row
equally. ``skill`` = 1 - model MAE / persistence MAE.

Usage::

    python -m src.evaluation.baselines MATCHED_CSV LINK_SCORES_CSV --output OUT.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from src.evaluation.export_matched import GEO_HASH, link_boundary_csv

TICKS_PER_S = 25
METRICS = {"density_veh_km": ("observed_density_veh_km", "persistence_density_veh_km"),
           "flow_veh_h": ("observed_flow_veh_h", "persistence_flow_veh_h")}


def boundary_csv(recording, cache_dir=".cache", geo_hash=GEO_HASH):
    return link_boundary_csv(cache_dir, recording, geo_hash)


def persistence(matched, boundary_csvs, step_s):
    """Return ``matched`` with persistence predictions for every row.

    ``boundary_csvs`` maps each recording to its link boundary counts (vehicles
    on each link and departures from it at every 0.04 s frame).
    """
    step = round(step_s * TICKS_PER_S)
    parts = []
    for recording, rows in matched.groupby("recording", sort=False):
        frame = pd.read_csv(boundary_csvs[recording],
                            usecols=["trajectory_time", "link_id", "link_exit_count", "on_link"])
        frame = frame[frame.link_id.isin(rows.link_id.unique())]
        frame["tick"] = (frame.trajectory_time * TICKS_PER_S).round().astype(int)
        for link, link_rows in rows.groupby("link_id", sort=False):
            link_frames = frame[frame.link_id == link].set_index("tick").sort_index()
            occupancy = link_frames.on_link
            departures = link_frames.link_exit_count
            first, last = int(departures.index.min()), int(departures.index.max())
            if len(departures) != last - first + 1:
                raise ValueError(f"{recording} link {link}: observations are not on a complete 0.04 s grid")
            # before[i] = departures during [first, first + i), as link_exit_count
            # at tau counts departures during [tau, tau + 0.04).
            before = np.concatenate(([0.0], departures.to_numpy(dtype=float).cumsum()))
            starts = (link_rows.interval_start_s.astype(float) * TICKS_PER_S).round().astype(int)
            vehicles, counts = [], []
            for start in starts:
                if start not in occupancy.index or start > last + 1:
                    raise ValueError(f"{recording} link {link}: no observation at t = {start / TICKS_PER_S} s")
                vehicles.append(float(occupancy[start]))
                begin = max(first, start - step)
                if start - begin <= 0:
                    raise ValueError(f"{recording} link {link}: no observations before t = {start / TICKS_PER_S} s")
                counts.append((before[start - first] - before[begin - first]) * step / (start - begin))
            part = link_rows.copy()
            part["persistence_link_vehicles"] = vehicles
            part["persistence_boundary_count"] = counts
            parts.append(part)
    result = pd.concat(parts).loc[matched.index]
    length_km = result.link_length_m.astype(float) / 1000
    result["persistence_density_veh_km"] = result.persistence_link_vehicles / length_km
    result["persistence_flow_veh_h"] = result.persistence_boundary_count * 3600 / step_s
    return result


def scores(rows):
    """Persistence MAE and RMSE per recording and pooled, in the layout of link_scores.csv."""
    out = []
    for metric, (observed, predicted) in METRICS.items():
        error = rows[predicted].astype(float) - rows[observed].astype(float)
        record = {"metric": metric, "model": "Persistence"}
        maes, mses = [], []
        for recording, part in error.groupby(rows.recording, sort=False):
            maes.append(part.abs().mean())
            mses.append((part ** 2).mean())
            record.update({f"{recording}_mae": maes[-1], f"{recording}_rmse": mses[-1] ** 0.5,
                           f"{recording}_n": len(part)})
        record.update({"pooled_equal_recording_mae": float(np.mean(maes)),
                       "pooled_equal_recording_rmse": float(np.mean(mses)) ** 0.5,
                       "pooled_equal_recording_n": len(error),
                       "pooled_row_weighted_mae": error.abs().mean(),
                       "pooled_row_weighted_rmse": float((error ** 2).mean()) ** 0.5,
                       "pooled_row_weighted_n": len(error)})
        out.append(record)
    return pd.DataFrame(out)


def with_skill(link_scores, baseline):
    """Stack model and persistence scores and add MAE skill relative to persistence."""
    table = pd.concat([link_scores, baseline], ignore_index=True)
    pools = [column[:-4] for column in table.columns if column.endswith("_mae")]
    for pool in pools:
        reference = table[table.model == "Persistence"].set_index("metric")[f"{pool}_mae"]
        table[f"{pool}_skill"] = 1 - table[f"{pool}_mae"] / table.metric.map(reference)
    return table


def build(matched_csv, link_scores_csv, output, cache_dir=".cache", geo_hash=GEO_HASH, step_s=5.0):
    matched = pd.read_csv(matched_csv)
    csvs = {recording: boundary_csv(recording, cache_dir, geo_hash) for recording in matched.recording.unique()}
    rows = persistence(matched, csvs, step_s)
    table = with_skill(pd.read_csv(link_scores_csv), scores(rows))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched_csv")
    parser.add_argument("link_scores_csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--geo-hash", default=GEO_HASH)
    parser.add_argument("--step", type=float, default=5.0)
    args = parser.parse_args()
    table = build(args.matched_csv, args.link_scores_csv, args.output, args.cache_dir, args.geo_hash, args.step)
    print(table[["metric", "model", "pooled_equal_recording_mae", "pooled_equal_recording_skill"]].to_string(index=False))


if __name__ == "__main__":
    main()
