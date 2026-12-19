"""Calibration sensitivity figure."""

import itertools
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from src.evaluation.manuscript_figures import render_sensitivity, sensitivity_slices  # noqa: E402

AXES = {"ctm": ("uf", "w", "kj", "q"), "pq": ("uf", "q"), "sq": ("uf", "kj", "q"), "ltm": ("uf", "w", "kj", "q")}
VALUES = {"uf": (10.0, 40.0, 80.0), "w": (5.0, 40.0), "kj": (150.0, 750.0), "q": (1000.0, 3000.0, 12000.0)}
NAMES = {"uf": "free_flow_speed_km_h", "w": "wave_speed_km_h", "kj": "jam_density_veh_km", "q": "capacity_veh_h"}
SELECTED = {"uf": 40.0, "w": 40.0, "kj": 750.0, "q": 3000.0}


def _calibration(root, recording="d1_rec"):
    directory = root / recording
    directory.mkdir(parents=True)
    report = {"models": {}}
    for model, axes in AXES.items():
        rows = []
        for combination in itertools.product(*(VALUES[axis] for axis in axes)):
            point = dict(zip(axes, combination))
            distance = sum(abs(point[axis] - SELECTED[axis]) / SELECTED[axis] for axis in axes)
            rows.append({"model": model, **point, "density_mae_veh_km": 5 + distance, "flow_mae_veh_h": 400 + distance})
        pd.DataFrame(rows).to_csv(directory / f"{model}_grid.csv", index=False)
        report["models"][model] = {"selected": {NAMES[axis]: SELECTED[axis] for axis in axes}}
    (directory / "calibration.json").write_text(json.dumps(report), encoding="utf-8")
    return recording


def test_slices_pass_through_the_selected_point(tmp_path):
    recording = _calibration(tmp_path)
    slices = sensitivity_slices(tmp_path, [recording])
    assert set(slices.series) == {"ctm", "pq_sq", "ltm"}
    jam = slices[(slices.series == "pq_sq") & (slices.parameter == "jam_density_veh_km")]
    assert set(jam.model) == {"sq"}
    for (series, parameter), part in slices.groupby(["series", "parameter"]):
        assert part.selected.sum() == 1
        assert part.loc[part.selected, "density_mae_veh_km"].iloc[0] == part.density_mae_veh_km.min()
    assert len(slices[(slices.series == "ctm") & (slices.parameter == "free_flow_speed_km_h")]) == 3


def test_render_writes_figure_and_table(tmp_path):
    recording = _calibration(tmp_path / "calibration")
    render_sensitivity(tmp_path / "calibration", [recording], ["Calibrated on rec"], tmp_path / "out")
    for name in ("calibration_sensitivity.pdf", "calibration_sensitivity.png", "calibration_sensitivity.csv"):
        assert (tmp_path / "out" / name).exists()
