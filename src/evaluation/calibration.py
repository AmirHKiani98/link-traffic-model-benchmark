"""Density MAE objective for selecting parameters within one recording.

To calibrate on the same basis as the primary comparison, pass the primary
links and the interval length as ``grid_step_s``: only results whose start lies
on ``grid_origin_s + k * grid_step_s`` are scored, so intervals do not overlap.
The observations are the values each result row echoes from preprocessing;
``export_matched`` verifies that these equal the independent observation file.
"""

import json
from pathlib import Path

from src.evaluation.cache_report import _extract


TICKS_PER_S = 25


def _on_grid(seconds, step_s, origin_s):
    ticks = round(float(seconds) * TICKS_PER_S)
    step = round(step_s * TICKS_PER_S)
    origin = round(origin_s * TICKS_PER_S)
    return (ticks - origin) % step == 0


def score_result_file(model, result_path, link_lengths_m, links=None, grid_step_s=None, grid_origin_s=0.0):
    with Path(result_path).open(encoding="utf-8") as source:
        rows = json.load(source)
    if not rows:
        raise ValueError("Cannot calibrate from an empty model result")
    if links is not None:
        links = {int(link) for link in links}
        rows = [row for row in rows if int(row["link_id"]) in links]
    if grid_step_s is not None:
        rows = [row for row in rows if _on_grid(row["trajectory_time"], grid_step_s, grid_origin_s)]
    if not rows:
        raise ValueError("No model results on the selected links and interval grid")
    errors = []
    if model == "LTM" and "new_occupancy" not in rows[0]:
        for row in rows:
            errors.append(abs(float(row["k"]) - float(row["next_k"])))
        metric = "local_cell_density_mae_veh_km"
    else:
        for row in rows:
            actual, predicted, _, _, length, _ = _extract(model, row)
            length = length or link_lengths_m[int(row["link_id"])]
            if length <= 0:
                raise ValueError("Link length must be positive")
            errors.append(abs(predicted - actual) * 1000 / length)
        metric = "link_density_mae_veh_km"
    return {"metric": metric, "n": len(errors), "mae": sum(errors) / len(errors)}
