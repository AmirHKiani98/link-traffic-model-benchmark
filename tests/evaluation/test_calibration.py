"""Calibration objective uses link density MAE and reports sample size."""

import json

from src.evaluation.calibration import score_result_file


def test_point_queue_density_objective_uses_link_length(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps([
        {"link_id": 1, "trajectory_time": 0, "new_occupancy": 3,
         "next_occupancy": 2, "new_outflow": 0, "actual_outflow": {"1": 0}},
        {"link_id": 1, "trajectory_time": 5, "new_occupancy": 1,
         "next_occupancy": 2, "new_outflow": 0, "actual_outflow": {"1": 0}},
    ]))
    result = score_result_file("PointQueue", path, {1: 100})
    assert result == {"metric": "link_density_mae_veh_km", "n": 2, "mae": 10}


def test_objective_can_use_primary_links_and_non_overlapping_grid(tmp_path):
    rows = []
    for link in (1, 5):
        for time, predicted in ((0, 3), (0.04, 9), (5, 1), (5.04, 9)):
            rows.append({"link_id": link, "trajectory_time": time, "new_occupancy": predicted,
                         "next_occupancy": 2, "new_outflow": 0, "actual_outflow": {"1": 0}})
    path = tmp_path / "results.json"
    path.write_text(json.dumps(rows))
    result = score_result_file("PointQueue", path, {1: 100, 5: 100}, links=(1,), grid_step_s=5)
    assert result == {"metric": "link_density_mae_veh_km", "n": 2, "mae": 10}
