"""Time steps, CFL conditions, and numerical sensitivity of the five models.

Writes, for the corridor geometry and the calibration grid:

- ``geometry.csv``: link length, number of cells, nominal and last cell length;
- ``ctm_substeps.csv``: CTM's internal substeps and their duration, and the
  largest Courant number, over the whole grid and at the selected parameters;
- ``link_travel_time.csv``: free-flow and backward-wave travel times of each
  link against the step, the condition for PQ, SQ, and LTM to read only
  cumulative counts at or before t;
- ``pw_courant.csv``: Courant numbers of PW's single explicit step, from the
  observed cell speeds at the start of every scored interval;
- ``numerical_sensitivity.csv``: density and flow errors on the matched rows
  for CTM and PW with Courant limits 1 (reported runs), 0.5, and 0.25 and
  with one unsubstepped 5-s step, which violates the CFL condition; PQ, SQ, and LTM
  have no internal discretization and are scored once.

Parameters are those of the cross-fitted design: each recording is scored with
the parameters selected on the other.

Usage::

    python -m src.evaluation.time_step --calibration-dir .cache/evaluation/protocol/calibration \\
        --recordings d1_20181029_0800_0830 d1_20181030_0830_0900 --output-dir OUT
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.common_utility.units import Units
from src.evaluation.grid_calibration import (AXES, DT_S, GRID, NAMES, CALIBRATED, GridProblem, calibration_source,
                                             full_values)
from src.model.pw import PW

TICKS_PER_S = 25
CTM_VARIANTS = {"courant_limit_1 (reported)": {}, "courant_limit_0.5": {"courant_limit": 0.5},
                "courant_limit_0.25": {"courant_limit": 0.25}, "single_step (no CFL)": {"substeps": 1}}
PW_VARIANTS = {"courant_limit_1 (reported)": {}, "courant_limit_0.5": {"courant_limit": 0.5},
               "courant_limit_0.25": {"courant_limit": 0.25}, "single_step (no CFL)": {"substeps": 1}}


def geometry_rows(geometry):
    return [{"link_id": link, "link_length_m": item["link_length_m"], "n_cells": len(item["cell_lengths_m"]),
             "nominal_cell_length_m": max(item["cell_lengths_m"]), "last_cell_length_m": item["cell_lengths_m"][-1],
             "shortest_cell_length_m": min(item["cell_lengths_m"])} for link, item in sorted(geometry.items())]


def ctm_substeps(speed_km_h, shortest_m, dt_s=DT_S, courant_limit=1.0):
    """Substeps CTM uses for its largest characteristic speed (as in ``CTM.predict``)."""
    speed = (speed_km_h * Units.KM_PER_HR).to(Units.M_PER_SEC).value
    return math.ceil(dt_s * speed / (shortest_m * courant_limit))


def ctm_substep_rows(geometry, selected, grid=GRID, dt_s=DT_S):
    """Substeps, substep duration, and Courant numbers over the grid and at the selected parameters."""
    rows = []
    speeds = sorted({max(uf, w) for uf in grid["uf"] for w in grid["w"]})
    for link, item in sorted(geometry.items()):
        shortest, nominal = min(item["cell_lengths_m"]), max(item["cell_lengths_m"])
        cases = [("grid", f"all {len(grid['uf']) * len(grid['w'])} (u_f, w) pairs", speeds)]
        cases += [("selected", label, [max(values["uf"], values["w"])]) for label, values in selected.items()]
        for scope, label, case_speeds in cases:
            steps = [ctm_substeps(speed, shortest, dt_s) for speed in case_speeds]
            courant = [(speed * Units.KM_PER_HR).to(Units.M_PER_SEC).value * dt_s / step
                       for speed, step in zip(case_speeds, steps)]
            rows.append({"link_id": link, "scope": scope, "parameters": label,
                         "shortest_cell_m": shortest, "substeps_min": min(steps), "substeps_max": max(steps),
                         "substep_s_min": dt_s / max(steps), "substep_s_max": dt_s / min(steps),
                         "courant_shortest_cell_max": max(c / shortest for c in courant),
                         "courant_nominal_cell_min": min(c / nominal for c in courant),
                         "courant_nominal_cell_max": max(c / nominal for c in courant)})
    return rows


def travel_time_rows(geometry, grid=GRID, dt_s=DT_S, selected_speeds=(), selected_waves=()):
    rows = []
    for link, item in sorted(geometry.items()):
        length = item["link_length_m"]
        for kind, axis in (("free-flow (PQ, SQ, LTM sending)", "uf"), ("backward wave (LTM receiving)", "w")):
            for speed in grid[axis]:
                travel = length / (speed * Units.KM_PER_HR).to(Units.M_PER_SEC).value
                rows.append({"link_id": link, "wave": kind, "speed_km_h": speed, "travel_time_s": travel,
                             "at_least_step": travel >= dt_s,
                             "selected": speed in (selected_speeds if axis == "uf" else selected_waves)})
    return rows


def pw_courant_rows(problem, recording, dt_s=DT_S):
    """Courant numbers ``v dt / L`` of a single 5-s step, for occupied cells at every scored interval start."""
    values, needed = [], []
    for task in problem.tasks["pw"]:
        lengths = [length.to(Units.M).value for length in task["cell_lengths"]]
        speeds = [max(0.0, speed.to(Units.M_PER_SEC).value) for speed in task["speeds"]]
        occupied = [density.to(Units.PER_M).value > 0 for density in task["densities"]]
        cell = [speed * dt_s / length for speed, length, busy in zip(speeds, lengths, occupied) if busy]
        values += cell
        needed.append(PW.cfl_substeps([s for s, b in zip(speeds, occupied) if b],
                                      [l for l, b in zip(lengths, occupied) if b], dt_s))
    values, needed = np.asarray(values), np.asarray(needed)
    return {"recording": recording, "occupied_cell_intervals": len(values),
            "share_courant_above_1": float((values > 1).mean()), "median_courant": float(np.median(values)),
            "p90_courant": float(np.quantile(values, 0.9)), "max_courant": float(values.max()),
            "intervals": len(needed), "share_intervals_needing_substeps": float((needed > 1).mean()),
            "cfl_substeps_median": float(np.median(needed)), "cfl_substeps_max": int(needed.max())}


def selected_parameters(calibration_dir, recordings, index):
    source = calibration_source(recordings, index, "cross")
    report = json.loads((Path(calibration_dir) / source / "calibration.json").read_text(encoding="utf-8"))
    return source, {model: full_values({axis: report["models"][model]["selected"][NAMES[axis]]
                                        for axis in AXES[model]}) for model in CALIBRATED}


def _score_rows(problem, model, values, options, recording, variant, step_s):
    rows = []
    for link, start, vehicles, count in problem.predictions(model, values, options):
        observed = problem.observed[(link, start)]
        length_km = problem.geometry[link]["link_length_m"] / 1000
        rows.append(((vehicles - observed["vehicles"]) / length_km, (count - observed["count"]) * 3600 / step_s))
    density, flow = np.asarray(rows).T
    return {"recording": recording, "model": model.upper(), "variant": variant, "n": len(rows),
            "density_mae_veh_km": float(np.abs(density).mean()), "density_rmse_veh_km": float(np.sqrt((density ** 2).mean())),
            "flow_mae_veh_h": float(np.abs(flow).mean()), "flow_rmse_veh_h": float(np.sqrt((flow ** 2).mean()))}


def sensitivity(problem, recording, selected, step_s=DT_S):
    """Scores of every numerical variant on the recording's matched rows."""
    rows = []
    for model in ("pq", "sq", "ltm"):
        rows.append(_score_rows(problem, model, selected[model], None, recording, "no internal discretization", step_s))
    for variant, options in CTM_VARIANTS.items():
        rows.append(_score_rows(problem, "ctm", selected["ctm"], options, recording, variant, step_s))
    for variant, options in PW_VARIANTS.items():
        rows.append(_score_rows(problem, "pw", None, options, recording, variant, step_s))
    return rows


def pooled(rows):
    """Mean of the recording MAEs; square root of the mean recording MSE (equal recording weights)."""
    frame = pd.DataFrame(rows)
    out = []
    for (model, variant), group in frame.groupby(["model", "variant"], sort=False):
        out.append({"recording": "pooled (equal weights)", "model": model, "variant": variant, "n": int(group.n.sum()),
                    "density_mae_veh_km": group.density_mae_veh_km.mean(),
                    "density_rmse_veh_km": math.sqrt((group.density_rmse_veh_km ** 2).mean()),
                    "flow_mae_veh_h": group.flow_mae_veh_h.mean(),
                    "flow_rmse_veh_h": math.sqrt((group.flow_rmse_veh_h ** 2).mean())})
    return out


def build(calibration_dir, recordings, output_dir, external=(), cache_dir=".cache", nodes_csv="traffic_lights.csv"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, pw_rows, selected_by_source = [], [], {}
    problems = {}
    for index, recording in enumerate(recordings):
        source, selected = selected_parameters(calibration_dir, recordings, index)
        selected_by_source[source] = selected
        problems[recording] = GridProblem(recording, ("pq", "sq", "ltm", "ctm", "pw"), cache_dir=cache_dir,
                                          nodes_csv=nodes_csv)
        rows += sensitivity(problems[recording], recording, selected)
        pw_rows.append(pw_courant_rows(problems[recording], recording))
    table = pd.DataFrame(rows + pooled(rows))
    for recording in external:
        problem = GridProblem(recording, ("pw",), cache_dir=cache_dir, nodes_csv=nodes_csv)
        for variant, options in PW_VARIANTS.items():
            table.loc[len(table)] = _score_rows(problem, "pw", None, options, recording, variant, DT_S)
        pw_rows.append(pw_courant_rows(problem, recording))
    table.to_csv(output / "numerical_sensitivity.csv", index=False)
    pd.DataFrame(pw_rows).to_csv(output / "pw_courant.csv", index=False)
    geometry = next(iter(problems.values())).geometry
    pd.DataFrame(geometry_rows(geometry)).to_csv(output / "geometry.csv", index=False)
    ctm_selected = {f"CTM calibrated on {source}": selected["ctm"] for source, selected in selected_by_source.items()}
    pd.DataFrame(ctm_substep_rows(geometry, ctm_selected)).to_csv(output / "ctm_substeps.csv", index=False)
    speeds = {selected[model]["uf"] for selected in selected_by_source.values() for model in ("pq", "sq", "ltm")}
    waves = {selected["ltm"]["w"] for selected in selected_by_source.values()}
    pd.DataFrame(travel_time_rows(geometry, selected_speeds=speeds, selected_waves=waves)).to_csv(
        output / "link_travel_time.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--recordings", nargs=2, required=True)
    parser.add_argument("--external", nargs="*", default=())
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--intersections", default="traffic_lights.csv")
    args = parser.parse_args()
    table = build(args.calibration_dir, args.recordings, args.output_dir, args.external, args.cache_dir,
                  args.intersections)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
