"""A signal state is assigned to the link that ends at the observed intersection."""

from types import SimpleNamespace

import polars as pl
from shapely.geometry import Point as POINT

from src.preprocessing.data_loader import DataLoader
from src.preprocessing.geo_loader import GeoLoader


def test_approach_link_is_the_link_ending_at_the_intersection():
    assert DataLoader.approach_link(2) == 1
    assert DataLoader.approach_link(1) == 0


def test_stopped_queue_at_second_intersection_gates_first_link(tmp_path):
    # Three intersections about 111 m apart give links 1 (I1 -> I2) and 2 (I2 -> I3).
    intersections = [POINT(23.0, 37.000), POINT(23.0, 36.999), POINT(23.0, 36.998)]
    geo = GeoLoader(locations=intersections, cell_length=20.0, testing=True,
                    cache=str(tmp_path))
    vehicles = tmp_path / "vehicles.csv"
    pl.DataFrame({
        # One vehicle stopped just upstream of I2, one moving just past I1.
        "lat": [36.99905, 36.99995],
        "lon": [23.0, 23.0],
        "speed": [0.0, 30.0],
        "trajectory_time": [0.0, 0.0],
        "link_id": [1, 1],
        "cell_id": [5, 1],
    }).write_csv(vehicles)

    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.geo_loader = geo
    loader.line_threshold = 20
    loader.time_interval = 0.04

    raw = pl.read_csv(loader._get_traffic_light_status(str(vehicles), "d1", "20181030", "0800_0830"))

    # The stopped vehicle near I2 sets the state of link 1, whose stop line is
    # I2. The moving vehicle near I1 controls no modelled link and is dropped.
    assert raw.select("loc_link_id", "all_veh_avg_speed").rows() == [(1, 0.0)]


def _status(tmp_path, rule, rows):
    intersections = [POINT(23.0, 37.000), POINT(23.0, 36.999), POINT(23.0, 36.998)]
    geo = GeoLoader(locations=intersections, cell_length=20.0, testing=True, cache=str(tmp_path))
    vehicles = tmp_path / f"vehicles_{rule}.csv"
    pl.DataFrame(rows).write_csv(vehicles)
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.geo_loader = geo
    loader.line_threshold = 20
    loader.time_interval = 0.04
    loader.signal_rule = rule
    loader.SIGNAL_CACHE_VERSION = DataLoader.SIGNAL_RULES[rule]
    raw = pl.read_csv(loader._get_traffic_light_status(str(vehicles), "d1", "20181030", "0800_0830"),
                      schema_overrides={"all_veh_avg_speed": pl.Float64})
    return sorted(raw.drop_nulls("all_veh_avg_speed").select("trajectory_time", "loc_link_id", "all_veh_avg_speed").rows())


def test_vehicle_stopped_past_the_stop_line_does_not_make_the_approach_red(tmp_path):
    # At t = 0 the only vehicle near I2 is stopped 5 m past it, on link 2 (for
    # example a taxi letting a passenger out); link 1 has no queue. At t = 0.04
    # a vehicle on link 1 approaches I2 at 30 km/h.
    rows = {"lat": [36.998955, 36.99905], "lon": [23.0, 23.0], "speed": [0.0, 30.0],
            "trajectory_time": [0.0, 0.04], "link_id": [2, 1], "cell_id": [1, 5]}
    # The radius rule (signal_v3) averaged the stopped vehicle into link 1's
    # state, which became red at t = 0.
    assert _status(tmp_path, "radius", rows) == [(0.0, 1, 0.0), (0.04, 1, 30.0)]
    # The approach rule uses only vehicles on link 1: no state at t = 0.
    assert _status(tmp_path, "approach", rows) == [(0.04, 1, 30.0)]
