"""Through-traffic share and downstream storage use on the corridor links.

Two checks from the preprocessing caches of one recording:

1. Composition. ``*_vehicle_on_corridor_*`` holds every vehicle matched to
   the corridor; ``*_fully_process_vehicles_*`` holds the through traffic the
   models use. Vehicles on the crossing streets are identified as in
   ``DataLoader._fully_process_vehicles`` (slope of latitude on longitude above
   0.5). Reports vehicles and vehicle-frames on the scored links.
2. Storage. At every 5-s instant on the recording clock, counts all
   along-corridor vehicles (through and side-street) on each link and in its
   first cell, and compares the maximum with the storage of three lanes at
   7 m per stopped vehicle. A link that never fills cannot block departures
   from the link upstream of it.

Usage::

    python -m src.evaluation.traffic_composition RECORDING [RECORDING ...] --output OUT.csv
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from src.evaluation.export_matched import GEO_HASH

TICKS_PER_S = 25
CROSSING_SLOPE = 0.5


def crossing_tracks(corridor):
    """Track ids whose trajectories run across the corridor."""
    ids = []
    for (track,), group in corridor.group_by(["track_id"]):
        if group.height > 1:
            lon, lat = group["lon"].to_numpy(), group["lat"].to_numpy()
            if np.ptp(lon) > 0 and np.polyfit(lon, lat, 1)[0] > CROSSING_SLOPE:
                ids.append(track)
    return ids


def composition(corridor, retained, links):
    crossing = crossing_tracks(corridor)
    along = corridor.filter(~pl.col("track_id").is_in(crossing))
    on_links = lambda frame: frame.filter(pl.col("link_id").is_in(list(links))).height
    return {"corridor_vehicles": corridor["track_id"].n_unique(), "crossing_vehicles": len(crossing),
            "along_corridor_vehicles": along["track_id"].n_unique(),
            "through_vehicles": retained["track_id"].n_unique(),
            "along_vehicle_frames": on_links(along), "through_vehicle_frames": on_links(retained),
            "through_share_of_vehicle_frames": on_links(retained) / on_links(along)}


def storage(corridor, crossing, link_lengths_m, first_cell_m, step_s=5.0, lanes=3, spacing_m=7.0):
    """Maximum along-corridor vehicles on each link and in its first cell at 5-s instants.

    ``first_cell_m`` is the length of each link's first cell (a mapping by
    link), or one length for every link.
    """
    step = round(step_s * TICKS_PER_S)
    sample = (corridor.filter(~pl.col("track_id").is_in(crossing))
              .with_columns((pl.col("trajectory_time") * TICKS_PER_S).round().cast(pl.Int64).alias("tick"))
              .filter(pl.col("tick") % step == 0))
    rows = {}
    for link, length in link_lengths_m.items():
        part = sample.filter(pl.col("link_id") == link)
        whole = part.group_by("tick").len()["len"].max() or 0
        first = part.filter(pl.col("cell_id") == 1).group_by("tick").len()["len"].max() or 0
        first_length = first_cell_m[link] if isinstance(first_cell_m, dict) else first_cell_m
        rows[link] = {"max_vehicles": whole, "storage_vehicles": lanes * length / spacing_m,
                      "max_share_of_storage": whole / (lanes * length / spacing_m),
                      "first_cell_max_vehicles": first, "first_cell_length_m": first_length,
                      "first_cell_storage_vehicles": lanes * first_length / spacing_m}
    return rows


def build(recordings, output, cache_dir=".cache", geo_hash=GEO_HASH, links=(1, 2, 3, 4)):
    cells = pl.read_csv(Path(cache_dir) / f"cells_{geo_hash}.csv")
    lengths = dict(cells.group_by("link_id").agg(pl.col("cell_length_meters").sum()).iter_rows())
    first_cell = dict(cells.filter(pl.col("cell_id") == 1).select("link_id", "cell_length_meters").iter_rows())
    downstream = [link + 1 for link in links if link + 1 in lengths]
    columns = ["track_id", "link_id", "cell_id", "trajectory_time", "lat", "lon"]
    rows = []
    for recording in recordings:
        corridor = pl.read_csv(Path(cache_dir) / f"{recording}_vehicle_on_corridor_{geo_hash}.csv", columns=columns)
        retained = pl.read_csv(Path(cache_dir) / f"{recording}_fully_process_vehicles_{geo_hash}.csv",
                               columns=["track_id", "link_id"])
        summary = composition(corridor, retained, links)
        crossing = crossing_tracks(corridor)
        use = storage(corridor, crossing, {link: lengths[link] for link in sorted(set(links) | set(downstream))},
                      first_cell)
        for link, values in use.items():
            rows.append({"recording": recording, "link_id": link,
                         "role": "scored" if link in links else "downstream only", **values, **summary})
    table = pl.DataFrame(rows)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(output)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--geo-hash", default=GEO_HASH)
    args = parser.parse_args()
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(build(args.recordings, args.output, args.cache_dir, args.geo_hash))


if __name__ == "__main__":
    main()
