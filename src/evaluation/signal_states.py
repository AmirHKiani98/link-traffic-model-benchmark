"""Inferred stop-line states at the matched interval starts (Table S2).

For each recording and link, counts the interval starts at which the stop line
at the link's downstream end is red, green, or unknown, and how often the state
changes before the 5-s interval ends. As a check on the inference, it also
reports, over all 0.04-s frames, how often a vehicle crosses the stop line
within the next 2 s when the frame is classified red or green.

Usage::

    python -m src.evaluation.signal_states MATCHED_CSV --output OUT.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from src.preprocessing.data_loader import DataLoader
from src.evaluation.export_matched import GEO_HASH, link_boundary_csv

TICKS_PER_S = 25


def status_csv(recording, cache_dir=".cache", geo_hash=GEO_HASH, threshold=0.5, version=None):
    version = version or DataLoader.SIGNAL_CACHE_VERSION
    return Path(cache_dir) / f"{recording}_processed_traffic_light_status_{version}_{threshold:g}_{geo_hash}.csv"


def boundary_csv(recording, cache_dir=".cache", geo_hash=GEO_HASH):
    return link_boundary_csv(cache_dir, recording, geo_hash)


def link_states(status, departures, starts, step_s=5.0, window_s=2.0):
    """Summarize one link.

    ``status``: state per tick (0 red, 1 green, NaN unknown), indexed by tick.
    ``departures``: stop-line departures per tick, where the value at tau counts
    departures during [tau, tau + 0.04). ``starts``: interval start ticks.
    """
    step, window = round(step_s * TICKS_PER_S), round(window_s * TICKS_PER_S)
    status = status.reindex(range(int(status.index.min()), int(status.index.max()) + 1))
    at = status.reindex(starts)
    red, green = [t for t, s in zip(starts, at) if s == 0], [t for t, s in zip(starts, at) if s == 1]
    within = lambda t, value: bool((status.loc[t + 1:t + step - 1] == value).any())
    # Departures during [tau, tau + window): exit counts at tau, ..., tau + window - 0.04.
    ahead = departures[::-1].rolling(window, min_periods=1).sum()[::-1]
    frames = status.reindex(ahead.index)
    return {"intervals": len(starts), "red_at_start": len(red), "green_at_start": len(green),
            "unknown_at_start": int(at.isna().sum()),
            "red_start_turns_green_within_interval": sum(within(t, 1) for t in red),
            "green_start_turns_red_within_interval": sum(within(t, 0) for t in green),
            "red_frames": int((frames == 0).sum()), "green_frames": int((frames == 1).sum()),
            "p_departure_within_2s_red_frame": float((ahead[frames == 0] > 0).mean()),
            "p_departure_within_2s_green_frame": float((ahead[frames == 1] > 0).mean())}


def build(matched_csv, output, cache_dir=".cache", geo_hash=GEO_HASH, step_s=5.0, signal_version=None):
    matched = pd.read_csv(matched_csv)
    rows = []
    for recording, part in matched.groupby("recording", sort=False):
        states = pd.read_csv(status_csv(recording, cache_dir, geo_hash, version=signal_version))
        states["tick"] = (states.trajectory_time * TICKS_PER_S).round().astype(int)
        frame = pd.read_csv(boundary_csv(recording, cache_dir, geo_hash),
                            usecols=["trajectory_time", "link_id", "link_exit_count"])
        frame["tick"] = (frame.trajectory_time * TICKS_PER_S).round().astype(int)
        for link, link_rows in part.groupby("link_id", sort=True):
            status = states[states.loc_link_id == link].set_index("tick").traffic_light_status.sort_index()
            if status.empty:
                status = pd.Series(float("nan"), index=states.tick.unique()).sort_index()
            # Departures from the link (its stop line), counted when a vehicle's link changes.
            departures = frame[frame.link_id == link].set_index("tick").link_exit_count.sort_index()
            starts = (link_rows.interval_start_s * TICKS_PER_S).round().astype(int).tolist()
            rows.append({"recording": recording, "link_id": link, "boundary_id": link_rows.boundary_id.iloc[0],
                         **link_states(status, departures, starts, step_s)})
    table = pd.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched_csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--geo-hash", default=GEO_HASH)
    parser.add_argument("--step", type=float, default=5.0)
    parser.add_argument("--signal-version", default=None,
                        help="Status files to read (default: the current rule). signal_v2 files assign each\n"
                             "state to the link that starts at the intersection (earlier rule, kept for comparison).")
    args = parser.parse_args()
    print(build(args.matched_csv, args.output, args.cache_dir, args.geo_hash, args.step, args.signal_version)
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
