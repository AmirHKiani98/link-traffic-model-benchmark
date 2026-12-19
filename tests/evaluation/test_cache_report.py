"""Five-model cache comparison uses common observations and measured boundaries."""

import csv
import json

import pytest

from src.evaluation.cache_report import evaluate


def _cache(tmp_path, model, row):
    folder = tmp_path / model
    folder.mkdir()
    (folder / "d1_20181029_0800_0830_geo_params.json").write_text(json.dumps([row]))


def _rows(tmp_path):
    common = {"link_id": 1, "trajectory_time": 0.0, "actual_outflow": {"1": 360.0}}
    _cache(tmp_path, "CTM", {**common, "cell_lengths_m": [100.0], "dt_seconds": 5.0,
                              "next_occupancy": [2.0], "new_occupancy": [3.0], "new_outflow": [720.0]})
    for model in ("PointQueue", "SpatialQueue", "LTM"):
        _cache(tmp_path, model, {**common, "next_occupancy": 2.0,
                                 "new_occupancy": 3.0, "new_outflow": 720.0,
                                 "link_length_m": 100.0})
    _cache(tmp_path, "PW", {**common, "cell_lengths": [100.0], "next_densities": [0.02],
                             "new_densities": [0.03], "outflow": [720.0]})


def test_cache_report_uses_same_link_truth_and_boundary(tmp_path):
    _rows(tmp_path)
    output = tmp_path / "report"
    assert evaluate(tmp_path, "d1_20181029_0800_0830", output) == 1
    with (output / "scores.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    density = next(row for row in scores if row["model"] == "CTM" and row["metric"] == "density_veh_km")
    assert float(density["mae"]) == 10.0


def test_cache_report_rejects_observation_mismatch(tmp_path):
    _rows(tmp_path)
    path = tmp_path / "PW" / "d1_20181029_0800_0830_geo_params.json"
    data = json.loads(path.read_text())
    data[0]["actual_outflow"] = {"1": 0.0}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Observation mismatch"):
        evaluate(tmp_path, "d1_20181029_0800_0830", tmp_path / "report")


def test_terminal_link_without_exit_observation_is_excluded_only_from_flow(tmp_path):
    _rows(tmp_path)
    for model in ("CTM", "PointQueue", "SpatialQueue", "LTM", "PW"):
        path = tmp_path / model / "d1_20181029_0800_0830_geo_params.json"
        rows = json.loads(path.read_text())
        terminal = {**rows[0], "link_id": 2, "actual_outflow": {"1": 0.0}}
        rows.append(terminal)
        path.write_text(json.dumps(rows))

    output = tmp_path / "report"
    evaluate(tmp_path, "d1_20181029_0800_0830", output)
    with (output / "scores.csv").open(newline="") as stream:
        scores = list(csv.DictReader(stream))
    with (output / "matched_five_models.csv").open(newline="") as stream:
        matched = list(csv.DictReader(stream))

    assert {row["metric"]: int(row["n"]) for row in scores if row["model"] == "CTM"} == {
        "density_veh_km": 2,
        "downstream_flow_veh_h": 1,
    }
    assert matched[1]["downstream_flow_observed"] == "False"
    assert matched[1]["observed_downstream_flow_veh_h"] == ""


def test_link_selection_for_manuscript_corridor(tmp_path):
    _rows(tmp_path)
    output = tmp_path / "report"
    assert evaluate(tmp_path, "d1_20181029_0800_0830", output,
                    include_links=[1]) == 1
    with (output / "coverage.json").open() as stream:
        coverage = json.load(stream)
    assert coverage["included_links"] == [1]
