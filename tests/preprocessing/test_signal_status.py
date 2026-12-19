"""Signal inference preserves missing movement observations."""

from types import SimpleNamespace

import polars as pl

from src.preprocessing.data_loader import DataLoader


def test_inferred_signal_states_and_missing_frame(tmp_path):
    source = tmp_path / "observed_speeds.csv"
    pl.DataFrame({
        "trajectory_time": [0.0, 0.08],
        "loc_link_id": [1, 1],
        "all_veh_avg_speed": [0.1, 0.8],
    }).write_csv(source)

    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.geo_loader = SimpleNamespace(get_hash_str=lambda: "test")
    loader.traffic_light_speed_threshold = 0.5
    loader.time_interval = 0.04

    output = loader._get_processed_traffic_light_status(
        str(source), "d1", "20181030", "0800_0830"
    )
    loader.traffic_light_status_file_dict = {
        ("d1", "20181030", "0800_0830"): output,
    }
    loader.traffic_light_status_dict = loader.get_traffic_light_status_dict(
        "d1", "20181030", "0800_0830"
    )

    assert loader.tl_status(0.0, 1) == 0
    assert loader.tl_status(0.04, 1) is None
    assert loader.tl_status(0.08, 1) == 1
    assert loader.tl_status(0.0, 2) is None


def test_signal_csv_with_long_leading_missing_speed_is_numeric(tmp_path):
    source = tmp_path / "speeds_with_leading_gaps.csv"
    pl.DataFrame({
        "trajectory_time": [round(i * 0.04, 2) for i in range(102)],
        "loc_link_id": [1] * 102,
        "all_veh_avg_speed": [None] * 101 + [1.0],
    }).write_csv(source)
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.geo_loader = SimpleNamespace(get_hash_str=lambda: "longgap")
    loader.traffic_light_speed_threshold = 0.5
    loader.time_interval = 0.04
    output = loader._get_processed_traffic_light_status(
        str(source), "d1", "20181030", "0800_0830")
    result = pl.read_csv(output, schema_overrides={"traffic_light_status": pl.Int64})
    assert result["traffic_light_status"][0] is None
    assert result["traffic_light_status"][-1] == 1
