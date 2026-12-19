"""Selection rules of the grid calibration."""

from src.evaluation.grid_calibration import (GRID, REFERENCE, TABLE2, grid_points, named, on_edge, select,
                                             tied_ranges)


def _row(uf, w, kj, q, mae, flow=0.0, error=""):
    return {"model": "ctm", "uf": uf, "w": w, "kj": kj, "q": q, "density_mae_veh_km": mae,
            "flow_mae_veh_h": flow, "error": error}


def test_select_treats_floating_noise_as_ties_and_reports_ranges():
    rows = [_row(50, 20, 600, 4500, 5.25 + 1e-15), _row(50, 15, 750, 4500, 5.25),
            _row(50, 40, 750, 4500, 5.25 + 2e-15), _row(40, 10, 450, 3000, 5.3), _row(10, 5, 150, 1000, 1.0, error="x")]
    best, tied = select(rows, "density_mae_veh_km")
    # The least restrictive tied point: largest values.
    assert (best["uf"], best["w"], best["kj"]) == (50, 40, 750)
    assert len(tied) == 3
    assert tied_ranges("ctm", tied) == {"free_flow_speed_km_h": [50, 50], "wave_speed_km_h": [15, 40],
                                        "jam_density_veh_km": [600, 750], "capacity_veh_h": [4500, 4500]}
    assert on_edge("ctm", best) == ["w", "kj"]


def test_grid_covers_reference_sets_and_only_used_parameters():
    for values in (REFERENCE, TABLE2):
        assert all(values[axis] in GRID[axis] for axis in GRID)
    assert len(grid_points("pq")) == len(GRID["uf"]) * len(GRID["q"])
    assert set(grid_points("sq")[0]) == {"uf", "kj", "q"}
    # Unused parameters take the reference values in reports and runs.
    assert named({"uf": 50.0, "q": 3000.0}) == {"free_flow_speed_km_h": 50.0, "wave_speed_km_h": 10.0,
                                                "jam_density_veh_km": 180.0, "capacity_veh_h": 3000.0}


def test_calibration_source_for_each_scheme():
    import pytest

    from src.evaluation.grid_calibration import calibration_source
    recs = ["a", "b"]
    assert [calibration_source(recs, i, "cross") for i in range(2)] == ["b", "a"]
    assert [calibration_source(recs, i, "in-sample") for i in range(2)] == ["a", "b"]
    assert calibration_source(["c"], 0, "external", source="a") == "a"
    with pytest.raises(ValueError):
        calibration_source(["a"], 0, "external", source="a")
    with pytest.raises(ValueError):
        calibration_source(["a", "b", "c"], 0, "cross")


def test_objective_sensitivity_scores_both_selected_points_on_both_recordings(tmp_path):
    import json

    import pandas as pd

    from src.evaluation.grid_calibration import objective_sensitivity

    def grid(rows):
        return pd.DataFrame([{"model": "pq", "uf": uf, "q": q, "n": 4, "density_mae_veh_km": d,
                              "density_rmse_veh_km": d, "flow_mae_veh_h": f, "flow_rmse_veh_h": f, "error": ""}
                             for uf, q, d, f in rows])

    for name, rows in {"a": [(10, 1000, 1.0, 9.0), (20, 1000, 2.0, 5.0)],
                       "b": [(10, 1000, 3.0, 8.0), (20, 1000, 4.0, 6.0)]}.items():
        (tmp_path / name).mkdir()
        grid(rows).to_csv(tmp_path / name / "pq_grid.csv", index=False)
    report = {"models": {"pq": {"selected": named({"uf": 10.0, "q": 1000.0}),
                                "flow_selected": named({"uf": 20.0, "q": 1000.0})}}}
    (tmp_path / "a" / "calibration.json").write_text(json.dumps(report))
    rows = objective_sensitivity(tmp_path, "a", "b", models=("pq",))
    by = {row["objective"]: row for row in rows}
    assert by["density"]["train_density_mae_veh_km"] == 1.0 and by["density"]["held_out_density_mae_veh_km"] == 3.0
    assert by["flow"]["train_flow_mae_veh_h"] == 5.0 and by["flow"]["held_out_flow_mae_veh_h"] == 6.0
    assert by["flow"]["free_flow_speed_km_h"] == 20.0 and by["flow"]["wave_speed_km_h"] is None
