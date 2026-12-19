"""Link arrivals and departures are counted when a vehicle's link changes."""

from types import SimpleNamespace
import json

import polars as pl

from src.preprocessing.data_loader import DataLoader, link_boundary_counts
from src.common_utility.units import Units


def test_link_counts_follow_link_membership_not_boundary_cells():
    # Vehicle 1 crosses link 1 -> 2 between frames 2 and 3. Vehicle 2 has no
    # frame 4, which counts as leaving link 1 and arriving again at frame 5.
    frames = pl.DataFrame({
        "track_id": [1] * 5 + [2] * 4,
        "trajectory_time": [0.0, 0.04, 0.08, 0.12, 0.16, 0.04, 0.08, 0.12, 0.2],
        "link_id": [1, 1, 1, 2, 2, 1, 1, 1, 1],
    })
    counts = link_boundary_counts(frames, [1, 2]).sort(["link_id", "trajectory_time"])
    link1 = counts.filter(pl.col("link_id") == 1)
    assert link1["link_entry_count"].to_list() == [1, 1, 0, 0, 0, 1]
    assert link1["link_exit_count"].to_list() == [0, 0, 1, 1, 0, 1]
    assert link1["on_link"].to_list() == [1, 2, 2, 1, 0, 1]
    link2 = counts.filter(pl.col("link_id") == 2)
    assert link2["link_entry_count"].to_list() == [0, 0, 0, 1, 0, 0]
    assert link2["link_exit_count"].to_list() == [0, 0, 0, 0, 1, 0]
    for link in (link1, link2):
        arrived = link["link_entry_count"].cum_sum().to_numpy()
        departed_before = link["link_exit_count"].shift(1).fill_null(0).cum_sum().to_numpy()
        assert (arrived - departed_before == link["on_link"].to_numpy()).all()


def test_cumulative_counts_use_link_boundary_counts(tmp_path):
    source = tmp_path / "link_counts.csv"
    pl.DataFrame({
        "link_id": [1, 1], "trajectory_time": [0.0, 0.04],
        "link_entry_count": [1, 2], "link_exit_count": [3, 4], "on_link": [5, 6],
    }).write_csv(source)

    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(
        cache_dir=str(tmp_path), get_hash_str=lambda _: "params"
    )
    loader.geo_loader = SimpleNamespace(
        links={1: SimpleNamespace(cells={1: None, 2: None, 3: None})},
        get_hash_str=lambda: "geo",
    )
    loader.time_interval = 0.04
    loader.link_boundary_files_dict = {
        ("d1", "20181030", "0800_0830"): str(source)
    }

    path = loader.get_cummulative_counts_file("d1", "20181030", "0800_0830")
    rows = pl.read_csv(path).sort("trajectory_time").to_dicts()

    assert [row["link_entry"] for row in rows] == [1, 2]
    assert [row["link_exit"] for row in rows] == [3, 4]
    assert [row["cumulative_link_entry"] for row in rows] == [1, 3]
    assert [row["cumulative_link_exit"] for row in rows] == [0, 3]
    assert [row["current_number_of_vehicles"] for row in rows] == [5, 6]


def test_cumulative_offset_keeps_final_count_after_recording():
    loader = DataLoader.__new__(DataLoader)
    source = pl.DataFrame({
        "link_id": [1, 1, 1],
        "trajectory_time": [0.0, 1.0, 2.0],
        "cumulative_link_entry": [1.0, 2.0, 3.0],
        "cumulative_link_exit": [0.0, 1.0, 2.0],
        "link_entry": [1.0, 1.0, 1.0],
        "current_number_of_vehicles": [1.0, 1.0, 1.0],
    })
    result = loader.get_cummulative_counts_based_on_t(source, t=1 * Units.S)
    assert result["cummulative_count_upstream_offset"].to_list() == [2.0, 3.0, 3.0]
    assert result["cummulative_count_downstream_offset"].to_list() == [1.0, 2.0, 2.0]
    assert loader.get_cummulative_counts(source, 5 * Units.S) == (3.0, 2.0)


def test_entry_and_exit_windows_follow_their_timestamp_conventions(tmp_path):
    source = tmp_path / "density_counts.csv"
    pl.DataFrame({
        "link_id": [1] * 6, "cell_id": [1, 1, 1, 2, 2, 2],
        "trajectory_time": [0.0, 0.04, 0.08] * 2,
        "entry_count": [5, 2, 3, 1, 1, 1], "exit_count": [4, 1, 2, 1, 1, 1],
    }).write_csv(source)
    links = tmp_path / "link_counts.csv"
    pl.DataFrame({
        "link_id": [1, 1, 1], "trajectory_time": [0.0, 0.04, 0.08],
        "link_entry_count": [7, 6, 9], "link_exit_count": [8, 3, 2], "on_link": [0, 0, 0],
    }).write_csv(links)
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path), dt=0.08 * Units.S,
                                    get_hash_str=lambda _: "params")
    loader.geo_loader = SimpleNamespace(get_hash_str=lambda: "geo",
                                        links={1: SimpleNamespace(cells={1: None, 2: None})})
    key = ("d1", "20181030", "0800_0830")
    loader.density_exit_entry_files_dict = {key: str(source)}
    loader.link_boundary_files_dict = {key: str(links)}
    inflow = loader.get_first_cell_inflow_dict(*key)
    outflow = loader.get_cell_outflow_dict(*key)
    # Arrivals during (t, t+dt]: rows at .04 and .08. The first cell carries the link's arrivals.
    assert inflow[1][0.0][1] == (6 + 9) / 0.08
    assert inflow[1][0.0][2] == (1 + 1) / 0.08
    # Departures during [t, t+dt): rows at 0 and .04. The last cell carries the link's departures.
    assert outflow[1][0.0][2] == (8 + 3) / 0.08
    assert outflow[1][0.0][1] == (4 + 1) / 0.08


def test_next_link_exit_is_the_link_departure_count(tmp_path):
    source = tmp_path / "cell_exits.csv"
    pl.DataFrame({
        "link_id": [1] * 6,
        "cell_id": [1] * 3 + [2] * 3,
        "trajectory_time": [0.0, 0.04, 0.08] * 2,
        "exit_count": [1, 2, 3, 4, 5, 6],
    }).write_csv(source)
    links = tmp_path / "link_counts.csv"
    pl.DataFrame({
        "link_id": [1, 1, 1], "trajectory_time": [0.0, 0.04, 0.08],
        "link_entry_count": [0, 0, 0], "link_exit_count": [7, 1, 5], "on_link": [0, 0, 0],
    }).write_csv(links)
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path), dt=0.08 * Units.S,
                                    get_hash_str=lambda _: "params")
    loader.geo_loader = SimpleNamespace(get_hash_str=lambda: "geo",
                                        links={1: SimpleNamespace(cells={1: None, 2: None})})
    loader.time_interval = 0.04
    key = ("d1", "20181030", "0800_0830")
    loader.density_exit_entry_files_dict = {key: str(source)}
    loader.link_boundary_files_dict = {key: str(links)}
    with open(loader.get_next_cell_exit_file(*key)) as source:
        cells = json.load(source)
    with open(loader.get_next_link_exit_file(*key)) as source:
        link = json.load(source)
    assert cells["1"]["0.0"] == {"1": 3, "2": 9}
    # Departures from the link during [0, 0.08), not the last cell's exits.
    assert link["1"]["0.0"] == 8
