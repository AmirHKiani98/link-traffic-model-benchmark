"""Persistence baseline uses only observations available at the interval start."""

import math

import pandas as pd
import pytest

from src.evaluation import baselines


def _boundary_csv(path):
    rows = [{"trajectory_time": round(tick * 0.04, 2), "link_id": 1, "link_entry_count": 0,
             "link_exit_count": int(tick in (1, 3, 7)), "on_link": 1 + tick} for tick in range(15)]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_persistence_carries_state_and_previous_count(tmp_path):
    path = tmp_path / "boundary.csv"
    _boundary_csv(path)
    matched = pd.DataFrame({
        "recording": ["r"] * 3, "link_id": [1] * 3,
        "interval_start_s": [0.12, 0.20, 0.40], "link_length_m": [100.0] * 3,
    })
    rows = baselines.persistence(matched, {"r": path}, step_s=0.2)
    # Occupancy at t is 1 + tick number.
    assert rows.persistence_link_vehicles.tolist() == [4.0, 6.0, 11.0]
    # Departures during [t - dt, t); the first row has only 3 of 5 frames and is scaled.
    assert rows.persistence_boundary_count.tolist() == pytest.approx([5 / 3, 2.0, 1.0])
    assert rows.persistence_density_veh_km.tolist() == pytest.approx([40.0, 60.0, 110.0])
    assert rows.persistence_flow_veh_h.iloc[1] == pytest.approx(2.0 * 3600 / 0.2)


def test_scores_pool_recordings_equally_and_skill_is_relative_to_persistence():
    rows = pd.DataFrame({
        "recording": ["a", "a", "b"],
        "observed_density_veh_km": [10.0, 10.0, 10.0], "persistence_density_veh_km": [12.0, 14.0, 10.0],
        "observed_flow_veh_h": [0.0, 0.0, 0.0], "persistence_flow_veh_h": [0.0, 0.0, 720.0],
    })
    table = baselines.scores(rows)
    density = table[table.metric == "density_veh_km"].iloc[0]
    assert density.a_mae == 3.0 and density.b_mae == 0.0
    assert density.pooled_equal_recording_mae == 1.5
    assert density.pooled_equal_recording_rmse == pytest.approx(math.sqrt((10.0 + 0.0) / 2))
    assert density.pooled_row_weighted_mae == pytest.approx(2.0)

    model = pd.DataFrame([{"metric": "density_veh_km", "model": "CTM", "a_mae": 1.5, "a_rmse": 2.0, "a_n": 2,
                           "b_mae": 0.0, "b_rmse": 0.0, "b_n": 1,
                           "pooled_equal_recording_mae": 0.75, "pooled_equal_recording_rmse": 1.0,
                           "pooled_equal_recording_n": 3, "pooled_row_weighted_mae": 1.0,
                           "pooled_row_weighted_rmse": 1.0, "pooled_row_weighted_n": 3}])
    skill = baselines.with_skill(model, table)
    ctm = skill[(skill.model == "CTM")].iloc[0]
    assert ctm.pooled_equal_recording_skill == pytest.approx(0.5)
    assert ctm.a_skill == pytest.approx(0.5)
