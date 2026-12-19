"""Through-traffic share and storage use from preprocessing tables."""

import polars as pl
import pytest

from src.evaluation import traffic_composition as tc


def _corridor():
    # Track 1 drives down the corridor (latitude falls as longitude rises),
    # track 2 crosses it (latitude rises with longitude), track 3 joins at link 2.
    rows = []
    for tick in range(0, 250, 125):
        t = tick / 25
        rows += [
            {"track_id": 1, "link_id": 1 + tick // 125, "cell_id": 1, "trajectory_time": t,
             "lat": 38.0 - 0.001 * tick, "lon": 23.0 + 0.0005 * tick},
            {"track_id": 2, "link_id": 1, "cell_id": 2, "trajectory_time": t,
             "lat": 38.0 + 0.001 * tick, "lon": 23.0 + 0.0005 * tick},
            {"track_id": 3, "link_id": 2, "cell_id": 1, "trajectory_time": t,
             "lat": 37.9 - 0.001 * tick, "lon": 23.1 + 0.0005 * tick},
        ]
    return pl.DataFrame(rows)


def test_composition_separates_crossing_and_through_vehicles():
    corridor = _corridor()
    assert tc.crossing_tracks(corridor) == [2]
    retained = corridor.filter(pl.col("track_id") == 1).select("track_id", "link_id")
    summary = tc.composition(corridor, retained, links=(1, 2))
    assert summary["along_corridor_vehicles"] == 2 and summary["through_vehicles"] == 1
    # Along-corridor frames on links 1-2: track 1 (2 frames) and track 3 (2 frames).
    assert summary["through_share_of_vehicle_frames"] == pytest.approx(0.5)


def test_storage_counts_all_along_corridor_vehicles_at_5s_instants():
    corridor = _corridor()
    use = tc.storage(corridor, crossing=[2], link_lengths_m={1: 70.0, 2: 70.0}, first_cell_m=21.0)
    # At t = 5 s, link 2 holds track 1 and track 3, both in its first cell.
    assert use[2]["max_vehicles"] == 2 and use[2]["first_cell_max_vehicles"] == 2
    assert use[2]["storage_vehicles"] == pytest.approx(30.0)
    assert use[2]["max_share_of_storage"] == pytest.approx(2 / 30)
    assert use[1]["max_vehicles"] == 1


def test_first_cell_storage_uses_each_links_first_cell():
    corridor = pl.DataFrame({"track_id": [1, 2], "link_id": [1, 2], "cell_id": [1, 1],
                             "trajectory_time": [0.0, 0.0], "lat": [0.0, 0.0], "lon": [0.0, 0.0]})
    use = tc.storage(corridor, crossing=[], link_lengths_m={1: 70.0, 2: 70.0}, first_cell_m={1: 21.0, 2: 28.0})
    assert use[1]["first_cell_storage_vehicles"] == pytest.approx(9.0)
    assert use[2]["first_cell_storage_vehicles"] == pytest.approx(12.0)
    assert use[2]["first_cell_length_m"] == 28.0
