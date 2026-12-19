"""Runtime benchmark helpers."""

import json

import pytest

from src.evaluation import runtime


def test_selected_values_reads_every_model(tmp_path):
    path = tmp_path / "parameters.json"
    item = {"free_flow_speed_km_h": 50, "wave_speed_km_h": 40, "jam_density_veh_km": 750, "capacity_veh_h": 3000}
    path.write_text(json.dumps({"recordings": {"rec": {"ctm": item, "pw": item}}}), encoding="utf-8")
    assert runtime.selected_values(path, "rec") == {
        model: {"uf": 50.0, "w": 40.0, "kj": 750.0, "q": 3000.0} for model in ("ctm", "pw")}


def test_timed_reports_median_and_range():
    calls = []
    median, low, high = runtime.timed(lambda: calls.append(1), 5)
    assert len(calls) == 5 and low <= median <= high


def test_sweep_estimate_scales_mean_point_time():
    estimate = runtime.sweep_estimate([0.1, 0.2, 0.3], 100)
    assert estimate["single_process_estimate_s"] == pytest.approx(20.0)
    assert estimate["sampled_points"] == 3
