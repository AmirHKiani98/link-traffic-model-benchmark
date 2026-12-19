"""Grid calibration and full runs on the primary comparison's basis.

Every model prediction is an independent one-step calculation: it starts from
the observed state at ``t`` and uses observed boundary inputs over
``[t, t + dt)``. A parameter set can therefore be scored on only the tasks whose
starts lie on the evaluation grid, which makes a wide grid search cheap. The task
fields that depend on the fundamental-diagram parameters are rebuilt for each
grid point with the same expressions the data loader uses; observed states,
boundary inflow, and signal status are shared. ``verify`` checks that these grid
predictions reproduce a cached full model run exactly.

The objective is link density MAE (veh/km) over links 1-4 and non-overlapping
``dt`` intervals, the quantity ranked in the primary comparison. Flow scores
are recorded for every grid point, and the flow-optimal point is reported as a
sensitivity check. PW is not calibrated: its scored density and boundary flow
use the observed speeds at ``t`` and do not depend on these four parameters.

    python -m src.evaluation.grid_calibration calibrate d1_20181029_0800_0830 \
        --output-dir .cache/evaluation/protocol/calibration
    python -m src.evaluation.grid_calibration verify d1_20181029_0800_0830 \
        --uf 30 --w 10 --kj 360 --q 6000
    python -m src.evaluation.grid_calibration verify-designs d1_20181029_0800_0830 d1_20181030_0830_0900 \
        --external d1_20181024_0830_0900 --calibration-dir .cache/evaluation/protocol/calibration \
        --output .cache/evaluation/protocol/verify_grid_vs_full.csv
    python -m src.evaluation.grid_calibration export d1_20181029_0800_0830 d1_20181030_0830_0900 \
        --calibration-dir .cache/evaluation/protocol/calibration --scheme cross \
        --output-dir .cache/evaluation/protocol/cross_calibrated/export
"""

import argparse
import csv
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count
from pathlib import Path

import pandas as pd
import polars as pl
from shapely.geometry import Point

from src.common_utility.units import Units
from src.evaluation.export_matched import (GEO_HASH, MODEL_DIRS, _model_values, _nonnegative, _result_file, _tick,
                                           corridor_geometry, export_recording, link_boundary_csv, observations)
from src.model.ctm import CTM
from src.model.ltm import LTM
from src.model.params import Parameters
from src.model.point_queue import PointQueue
from src.model.pw import PW
from src.model.spatial_queue import SpatialQueue
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.geo_loader import GeoLoader


CLASSES = {"ctm": CTM, "pq": PointQueue, "sq": SpatialQueue, "ltm": LTM, "pw": PW}
# Parameters each model's scored density and boundary flow depend on.
AXES = {"ctm": ("uf", "w", "kj", "q"), "pq": ("uf", "q"), "sq": ("uf", "kj", "q"),
        "ltm": ("uf", "w", "kj", "q")}
CALIBRATED = tuple(AXES)
NAMES = {"uf": "free_flow_speed_km_h", "w": "wave_speed_km_h", "kj": "jam_density_veh_km",
         "q": "capacity_veh_h"}
# Default Parameters() values: the fixed baseline used before calibration.
REFERENCE = {"uf": 15.0, "w": 10.0, "kj": 180.0, "q": 3000.0}
# Manuscript Table 2 values converted to the whole three-lane link.
TABLE2 = {"uf": 30.0, "w": 10.0, "kj": 360.0, "q": 6000.0}
# Link totals for three lanes. Both reference sets lie on the grid.
GRID = {
    "uf": (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 70.0, 80.0),
    "w": (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0),
    "kj": (150.0, 180.0, 200.0, 250.0, 300.0, 360.0, 450.0, 600.0, 750.0),
    "q": (1000.0, 1500.0, 2000.0, 3000.0, 4500.0, 6000.0, 9000.0, 12000.0),
}
DT_S = 5.0
CELL_LENGTH_M = (5.0 * Units.S * (15 * Units.KM_PER_HR)).to(Units.M).value
LINKS = (1, 2, 3, 4)
# Stop-line inference used by every loader in this process: "approach" (the
# default rule, signal_v4) or "radius" (the earlier rule, signal_v3, kept for
# comparison). Set by --signal-rule.
SIGNAL_RULE = "approach"
SCORE_FIELDS = ("n", "density_mae_veh_km", "density_rmse_veh_km", "flow_mae_veh_h", "flow_rmse_veh_h")


def split_recording(recording):
    location, date, start, end = recording.split("_")
    return location, date, f"{start}_{end}"


def full_values(values):
    """Fill parameters a model does not use with the reference values."""
    return {axis: float(values.get(axis, REFERENCE[axis])) for axis in REFERENCE}


def named(values):
    """Full parameter values keyed by their report names."""
    return {NAMES[axis]: value for axis, value in full_values(values).items()}


def parameters(values, cache_dir=".cache", dt_s=DT_S):
    values = full_values(values)
    return Parameters(vehicle_length=5.0 * Units.M, free_flow_speed=values["uf"] * Units.KM_PER_HR,
                      wave_speed=values["w"] * Units.KM_PER_HR, num_lanes=3,
                      jam_density_link=values["kj"] * Units.PER_KM, dt=float(dt_s) * Units.S,
                      q_max=values["q"] * Units.PER_HR, cache_dir=str(cache_dir))


def loader(recording, params, cache_dir=".cache", nodes_csv="traffic_lights.csv", cell_length_m=CELL_LENGTH_M,
           signal_rule=None):
    nodes = pl.read_csv(nodes_csv).select("lat", "lon").to_numpy().tolist()
    geo = GeoLoader(locations=[Point(lon, lat) for lat, lon in nodes], cache=str(cache_dir), cell_length=cell_length_m)
    location, date, time_range = split_recording(recording)
    return DataLoader(fp_location=location, fp_date=date, fp_time=time_range, geo_loader=geo, params=params,
                      signal_rule=signal_rule or SIGNAL_RULE)


def signal_version(signal_rule=None):
    return DataLoader.SIGNAL_RULES[signal_rule or SIGNAL_RULE]


def _key(task):
    return int(task["link_id"]), round(float(task["trajectory_time"]), 2)


def _offsets(dl, recording, speeds_km_h, column, keys):
    """Cumulative count at t + dt - L / speed, as the data loader computes it, for each speed."""
    counts = pl.read_csv(dl.link_cumulative_counts_file[split_recording(recording)])
    result = {}
    for speed in speeds_km_h:
        quantity = float(speed) * Units.KM_PER_HR
        frame = dl.get_cummulative_counts_based_on_t(
            counts, link_based_t={link.link_id: dl.params.dt - (link.get_length() / quantity)
                                  for _, link in dl.geo_loader.links.items()})
        values = {}
        for row in frame.select("link_id", "trajectory_time", column).iter_rows():
            key = (int(row[0]), round(float(row[1]), 2))
            if key in keys:
                values[key] = row[2]
        if len(values) != len(keys):
            raise ValueError(f"Cumulative counts miss {len(keys) - len(values)} grid tasks for speed {speed}")
        result[float(speed)] = values
    return result


class GridProblem:
    """Grid tasks, observations, and parameter-dependent inputs for one recording."""

    def __init__(self, recording, models, grid=GRID, cache_dir=".cache", nodes_csv="traffic_lights.csv",
                 links=LINKS, step_s=DT_S, geo_hash=GEO_HASH):
        self.recording, self.step_s, self.links = recording, float(step_s), tuple(links)
        self.nodes_csv = nodes_csv
        cache_dir = Path(cache_dir)
        # The loader writes (or reuses) the observation files read below.
        dl = loader(recording, parameters(REFERENCE, cache_dir, self.step_s), cache_dir, nodes_csv)
        if dl.geo_loader.get_hash_str() != geo_hash:
            raise ValueError(f"Geometry hash {dl.geo_loader.get_hash_str()} differs from {geo_hash}")
        self.geometry = corridor_geometry(cache_dir / f"cells_{geo_hash}.csv", nodes_csv, self.links)
        self.observed, _ = observations(cache_dir / f"{recording}_density_entry_exit_{geo_hash}.csv",
                                        link_boundary_csv(cache_dir, recording, geo_hash),
                                        self.links, self.geometry, self.step_s)
        self.tasks = {}
        location, date, time_range = split_recording(recording)
        for model in models:
            dl.prepare(CLASSES[model].__name__, location, date, time_range)
            tasks = [task for task in dl.tasks
                     if int(task["link_id"]) in self.links
                     and (int(task["link_id"]), _tick(float(task["trajectory_time"]))) in self.observed]
            if len(tasks) != len(self.observed):
                raise ValueError(f"{model} has {len(tasks)} grid tasks for {len(self.observed)} observed intervals")
            self.tasks[model] = tasks
        keys = {_key(task) for tasks in self.tasks.values() for task in tasks}
        speeds = set(grid["uf"]) | {REFERENCE["uf"]}
        waves = set(grid["w"]) | {REFERENCE["w"]}
        self.upstream = _offsets(dl, recording, sorted(speeds), "cummulative_count_upstream_offset", keys)
        self.downstream = _offsets(dl, recording, sorted(waves), "cummulative_count_downstream_offset", keys)
        self.capacities = {}
        for kj in sorted(set(grid["kj"]) | {REFERENCE["kj"]}):
            self.capacities[float(kj)] = dl.geo_loader.get_cell_capacities(
                parameters({**REFERENCE, "kj": kj}, cache_dir, self.step_s))

    def ensure(self, values, cache_dir=".cache"):
        """Add offsets and capacities for parameter values that are not on the grid."""
        values = full_values(values)
        if values["uf"] in self.upstream and values["w"] in self.downstream and values["kj"] in self.capacities:
            return
        keys = {_key(task) for tasks in self.tasks.values() for task in tasks}
        dl = loader(self.recording, parameters(REFERENCE, cache_dir, self.step_s), cache_dir, self.nodes_csv)
        if values["uf"] not in self.upstream:
            self.upstream.update(_offsets(dl, self.recording, [values["uf"]], "cummulative_count_upstream_offset", keys))
        if values["w"] not in self.downstream:
            self.downstream.update(_offsets(dl, self.recording, [values["w"]], "cummulative_count_downstream_offset", keys))
        if values["kj"] not in self.capacities:
            self.capacities[values["kj"]] = dl.geo_loader.get_cell_capacities(parameters(values, cache_dir, self.step_s))

    def patched(self, model, task, values):
        values = full_values(values)
        key = _key(task)
        task = dict(task)
        q_max = values["q"] * Units.PER_HR
        if model == "ctm":
            free_flow_speed = values["uf"] * Units.KM_PER_HR
            wave_speed = values["w"] * Units.KM_PER_HR
            task.update(q_max=q_max, free_flow_speed=free_flow_speed, wave_speed=wave_speed,
                        cell_capacities=list(self.capacities[values["kj"]][key[0]]),
                        flow_capacity=(q_max * task["dt"]).to(1).value,
                        alpha=(wave_speed / free_flow_speed).to(1).value)
        elif model in ("pq", "sq"):
            task.update(q_max_up=q_max, q_max_down=q_max,
                        cummulative_count_upstream_offset=self.upstream[values["uf"]][key])
            if model == "sq":
                task["k_j"] = values["kj"] * Units.PER_KM
        elif model == "ltm":
            task.update(q_max=q_max, jam_density_link=values["kj"] * Units.PER_KM,
                        N_up_free=self.upstream[values["uf"]][key],
                        N_down_wave=self.downstream[values["w"]][key])
        else:
            raise ValueError(f"No parameter patch for {model}")
        return task

    def predictions(self, model, values, options=None):
        """Yield ``(link, start_tick, link vehicles, boundary count)`` for every grid task.

        ``options`` are added to every task, e.g. a CTM Courant limit; PW, which
        has no calibrated parameters, runs its tasks as prepared.
        """
        for task in self.tasks[model]:
            task = self.patched(model, task, values) if model in AXES else dict(task)
            task.update(options or {})
            row = CLASSES[model].run(task)
            link, start = int(row["link_id"]), _tick(float(row["trajectory_time"]))
            _, vehicles, count, _, _ = _model_values(model, row, self.geometry[link], self.step_s)
            label = f"{model} link {link} t={start}"
            yield (link, start, sum(_nonnegative(value, label) for value in vehicles),
                   _nonnegative(count, label + " count"))

    def score(self, model, values, options=None):
        density, flow = [], []
        for link, start, vehicles, count in self.predictions(model, values, options):
            observed = self.observed[(link, start)]
            density.append((vehicles - observed["vehicles"]) / (self.geometry[link]["link_length_m"] / 1000))
            flow.append((count - observed["count"]) * 3600 / self.step_s)
        return {"n": len(density),
                "density_mae_veh_km": sum(map(abs, density)) / len(density),
                "density_rmse_veh_km": math.sqrt(sum(e * e for e in density) / len(density)),
                "flow_mae_veh_h": sum(map(abs, flow)) / len(flow),
                "flow_rmse_veh_h": math.sqrt(sum(e * e for e in flow) / len(flow))}


_PROBLEM = None


def _init_worker(problem):
    global _PROBLEM
    _PROBLEM = problem


def _evaluate(job):
    model, values = job
    try:
        return {"model": model, **values, **_PROBLEM.score(model, values), "error": ""}
    except ValueError as error:
        return {"model": model, **values, **{field: "" for field in SCORE_FIELDS}, "error": str(error)}


def grid_points(model, grid=GRID):
    axes = AXES[model]
    return [dict(zip(axes, combination)) for combination in itertools.product(*(grid[axis] for axis in axes))]


TIE_TOLERANCE = 1e-9


def select(rows, metric, tolerance=TIE_TOLERANCE):
    """Best grid point and the set of points within ``tolerance`` of it.

    Tied points give the same training score up to floating-point summation
    order, so the training data do not distinguish them. In practice ties occur
    in jam density and wave speed above a threshold, where the corresponding
    supply constraint never binds on the training recording. The least
    restrictive tied point (largest values) is returned, so that a constraint
    which never bound during training is not made binding by an arbitrary
    choice; the tied range of each parameter is reported.
    """
    valid = [row for row in rows if row["error"] == "" and row[metric] != ""]
    if not valid:
        raise ValueError("No valid grid point")
    lowest = min(row[metric] for row in valid)
    tied = [row for row in valid if row[metric] - lowest <= tolerance]
    axes = AXES[tied[0]["model"]]
    largest = {axis: max(row[axis] for row in tied) for axis in axes}
    matches = [row for row in tied if all(row[axis] == largest[axis] for axis in axes)]
    if not matches:
        raise ValueError(f"No tied point has the largest value of every parameter: {largest}")
    return matches[0], tied


def tied_ranges(model, tied):
    return {NAMES[axis]: [min(row[axis] for row in tied), max(row[axis] for row in tied)] for axis in AXES[model]}


def on_edge(model, values, grid=GRID):
    """Axes whose selected value is the smallest or largest grid value."""
    return [axis for axis in AXES[model] if values[axis] in (min(grid[axis]), max(grid[axis]))]


def calibrate(recording, output_dir, models=CALIBRATED, grid=GRID, workers=None, cache_dir=".cache",
              nodes_csv="traffic_lights.csv"):
    started = time.perf_counter()
    problem = GridProblem(recording, models, grid, cache_dir, nodes_csv)
    prepared = time.perf_counter() - started
    out = Path(output_dir) / recording
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, cpu_count() - 2)
    report = {"recording": recording, "objective": "link density MAE (veh/km), links 1-4, non-overlapping 5 s intervals",
              "sensitivity_objective": "boundary flow MAE (veh/h)", "dt_s": problem.step_s, "links": list(problem.links),
              "intervals_per_model": len(problem.observed), "grid": {NAMES[a]: list(v) for a, v in grid.items()},
              "preparation_seconds": prepared, "models": {}}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(problem,)) as pool:
        for model in models:
            model_started = time.perf_counter()
            jobs = [(model, values) for values in grid_points(model, grid)]
            rows = list(pool.map(_evaluate, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
            fields = ["model", *AXES[model], *SCORE_FIELDS, "error"]
            with (out / f"{model}_grid.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            chosen, ties = select(rows, "density_mae_veh_km")
            flow_chosen, flow_ties = select(rows, "flow_mae_veh_h")
            references = {name: {**named(values), **problem.score(model, values)}
                          for name, values in (("baseline", REFERENCE), ("table2", TABLE2))}
            report["models"][model] = {
                "axes": [NAMES[axis] for axis in AXES[model]], "grid_points": len(rows),
                "invalid_points": sum(1 for row in rows if row["error"]),
                "selected": {**named(chosen), **{f: chosen[f] for f in SCORE_FIELDS}},
                "selected_ties": len(ties), "selected_tied_ranges": tied_ranges(model, ties),
                "selected_on_grid_edge": [NAMES[a] for a in on_edge(model, chosen, grid)],
                "tied_range_reaches_grid_edge": sorted({NAMES[a] for row in ties for a in on_edge(model, row, grid)}),
                "flow_selected": {**named(flow_chosen), **{f: flow_chosen[f] for f in SCORE_FIELDS}},
                "flow_selected_ties": len(flow_ties), "flow_selected_tied_ranges": tied_ranges(model, flow_ties),
                "flow_selected_on_grid_edge": [NAMES[a] for a in on_edge(model, flow_chosen, grid)],
                "reference_scores": references, "grid_seconds": time.perf_counter() - model_started,
            }
            (out / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{recording} {model}: {chosen} ({len(rows)} points, {time.perf_counter() - model_started:.0f} s)")
    return report


def tie_sensitivity(calibration_dir, train, test, models=CALIBRATED, metric="density_mae_veh_km"):
    """Held-out scores on ``test`` of every point tied on ``train``, from the two grid files."""
    result = {}
    for model in models:
        trained = pd.read_csv(Path(calibration_dir) / train / f"{model}_grid.csv")
        tested = pd.read_csv(Path(calibration_dir) / test / f"{model}_grid.csv")
        valid = trained[trained.error.isna() | (trained.error == "")]
        tied = valid[valid[metric] - valid[metric].min() <= TIE_TOLERANCE]
        held = tied.merge(tested, on=list(AXES[model]), suffixes=("_train", "_test"), validate="one_to_one")
        result[model] = {"train": train, "test": test, "tied_points": len(tied),
                         **{f"held_out_{field}_{bound}": float(getattr(held[f"{field}_test"], bound)())
                            for field in ("density_mae_veh_km", "flow_mae_veh_h") for bound in ("min", "max")}}
    return result


OBJECTIVES = {"density": ("selected", "density_mae_veh_km"), "flow": ("flow_selected", "flow_mae_veh_h")}


def objective_sensitivity(calibration_dir, train, test, models=CALIBRATED):
    """Training and held-out scores of the density-optimal and flow-optimal points.

    The points are those reported in ``train``'s ``calibration.json``; both are
    looked up in the two grid files, so no model is run.
    """
    report = json.loads((Path(calibration_dir) / train / "calibration.json").read_text(encoding="utf-8"))
    rows = []
    for model in models:
        trained = pd.read_csv(Path(calibration_dir) / train / f"{model}_grid.csv")
        tested = pd.read_csv(Path(calibration_dir) / test / f"{model}_grid.csv")
        for objective, (key, _) in OBJECTIVES.items():
            point = report["models"][model][key]
            values = {axis: point[NAMES[axis]] for axis in AXES[model]}
            found = []
            for grid in (trained, tested):
                match = grid[(grid[list(values)] - pd.Series(values)).abs().max(axis=1) < 1e-9]
                if len(match) != 1:
                    raise ValueError(f"{model} {objective}: {len(match)} grid rows match {values}")
                found.append(match.iloc[0])
            rows.append({"model": model, "objective": objective, "calibrated_on": train, "scored_on": test,
                         **{NAMES[axis]: (values.get(axis)) for axis in NAMES},
                         **{f"{split}_{field}": float(row[field]) for split, row in zip(("train", "held_out"), found)
                            for field in SCORE_FIELDS}})
    return rows


def verify(recording, values, models=CALIBRATED, cache_dir=".cache", nodes_csv="traffic_lights.csv",
           geo_hash=GEO_HASH, problem=None):
    """Largest difference between grid predictions and the cached full run for ``values``."""
    parameter_hash = parameters(values, cache_dir).get_hash_str()
    problem = problem or GridProblem(recording, models, cache_dir=cache_dir, nodes_csv=nodes_csv)
    problem.ensure(values, cache_dir)
    result = {"recording": recording, "parameter_hash": parameter_hash, **named(values), "models": {}}
    for model in models:
        path = _result_file(cache_dir, MODEL_DIRS[model], recording, geo_hash, parameter_hash)
        cached = {}
        for row in json.loads(path.read_text(encoding="utf-8")):
            link, start = int(row["link_id"]), _tick(float(row["trajectory_time"]))
            if (link, start) in problem.observed:
                _, vehicles, count, _, _ = _model_values(model, row, problem.geometry[link], problem.step_s)
                cached[(link, start)] = (sum(vehicles), count)
        vehicle_gap = count_gap = 0.0
        compared = 0
        for link, start, vehicles, count in problem.predictions(model, values):
            reference = cached[(link, start)]
            vehicle_gap = max(vehicle_gap, abs(vehicles - reference[0]))
            count_gap = max(count_gap, abs(count - reference[1]))
            compared += 1
        result["models"][model] = {"result_file": str(path), "compared": compared,
                                   "max_abs_vehicle_difference": vehicle_gap, "max_abs_count_difference": count_gap}
    return result


def run_full(recording, model, values, cache_dir=".cache", nodes_csv="traffic_lights.csv", workers=4,
             batch_size=50000, dt_s=DT_S):
    """Run one model over every task with the standard pipeline and return the parameter hash."""
    params = parameters(values, cache_dir, dt_s)
    location, date, time_range = split_recording(recording)
    instance = CLASSES[model](fp_location=location, fp_date=date, fp_time=time_range)
    instance.dl = loader(recording, params, cache_dir, nodes_csv)
    instance.run_with_multiprocessing(num_processes=workers, batch_size=batch_size)
    return params.get_hash_str()


def verify_designs(calibration_dir, recordings, external=(), cache_dir=".cache", nodes_csv="traffic_lights.csv"):
    """``verify`` for every parameter set the designs export.

    On each calibration recording: the fixed baseline, the Table 2 values, and
    each model's parameters selected on every calibration recording (the
    cross-fitted and in-sample designs). On each external recording: the
    parameters selected on every calibration recording. Returns one row per
    recording, parameter set, and model.
    """
    selected = {}
    for source in recordings:
        report = json.loads((Path(calibration_dir) / source / "calibration.json").read_text(encoding="utf-8"))
        selected[source] = {model: {axis: report["models"][model]["selected"][NAMES[axis]] for axis in REFERENCE}
                            for model in CALIBRATED}
    rows = []
    for recording in (*recordings, *external):
        problem = GridProblem(recording, CALIBRATED, cache_dir=cache_dir, nodes_csv=nodes_csv)
        sets = [] if recording in external else [("baseline", {m: REFERENCE for m in CALIBRATED}),
                                                 ("table2", {m: TABLE2 for m in CALIBRATED})]
        sets += [(f"selected on {source}", selected[source]) for source in recordings]
        for label, values in sets:
            for model in CALIBRATED:
                check = verify(recording, values[model], (model,), cache_dir, nodes_csv, problem=problem)
                check = check["models"][model]
                rows.append({"recording": recording, "parameters": label, "model": model,
                             "compared": check["compared"],
                             "max_abs_vehicle_difference": check["max_abs_vehicle_difference"],
                             "max_abs_count_difference": check["max_abs_count_difference"]})
    return rows


def calibration_source(recordings, index, scheme, source=None):
    """Recording whose calibration supplies the parameters for ``recordings[index]``."""
    if scheme == "cross":
        if len(recordings) != 2:
            raise ValueError("The cross scheme needs exactly two recordings")
        return recordings[1 - index]
    if scheme == "in-sample":
        return recordings[index]
    if scheme == "external":
        if source is None or source in recordings:
            raise ValueError("The external scheme needs a source recording that is not scored")
        return source
    if scheme == "fixed":
        return None
    raise ValueError(f"Unknown scheme {scheme!r}")


def export(recordings, calibration_dir, scheme, output_dir, cache_dir=".cache", nodes_csv="traffic_lights.csv",
           workers=4, source=None, fixed_values=None, dt_s=DT_S):
    """Run each model with its calibrated parameters and export every recording for ``matched.py``.

    ``cross`` scores each recording with parameters selected on the other
    recording; ``in-sample`` uses parameters selected on the same recording;
    ``external`` scores every recording with parameters selected on ``source``,
    a recording that is not scored; ``fixed`` runs every model with
    ``fixed_values`` (and time step ``dt_s``) on every recording. PW runs with
    the reference parameters, which do not affect its scores.
    """
    plan = {}
    for index, recording in enumerate(recordings):
        source_recording = calibration_source(recordings, index, scheme, source)
        report = None
        if source_recording is not None:
            report = json.loads((Path(calibration_dir) / source_recording / "calibration.json").read_text(encoding="utf-8"))
        hashes, chosen = {}, {}
        for model in MODEL_DIRS:
            if model in CALIBRATED and report is not None:
                selected = report["models"][model]["selected"]
                values = {axis: selected[NAMES[axis]] for axis in REFERENCE}
            elif model in CALIBRATED and fixed_values is not None:
                values = full_values(fixed_values)
            else:
                values = dict(REFERENCE)
            hashes[model] = run_full(recording, model, values, cache_dir, nodes_csv, workers, dt_s=dt_s)
            chosen[model] = {"calibrated_on": source_recording if model in CALIBRATED else None,
                             "parameter_hash": hashes[model], "dt_s": dt_s, **named(values)}
        export_recording(recording, output_dir, cache_dir=cache_dir, model_hashes=hashes, nodes_csv=nodes_csv,
                         step_s=dt_s, signal_version=signal_version())
        plan[recording] = chosen
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    summary = {"scheme": scheme, "signal_rule": SIGNAL_RULE, "geo_hash": GEO_HASH, "recordings": plan}
    if scheme == "cross":
        summary["tie_sensitivity"] = {recording: tie_sensitivity(calibration_dir, recordings[1 - index], recording)
                                      for index, recording in enumerate(recordings)}
    (Path(output_dir) / "parameters.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return plan


def _values_from(args):
    return {axis: getattr(args, axis) for axis in REFERENCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache-dir", default=".cache")
    common.add_argument("--intersections", default="traffic_lights.csv")
    common.add_argument("--workers", type=int, default=None)
    common.add_argument("--signal-rule", choices=tuple(DataLoader.SIGNAL_RULES), default="approach",
                        help="Stop-line inference: approach (default) or radius (earlier rule, signal_v3, for comparison)")
    values = argparse.ArgumentParser(add_help=False)
    for axis in REFERENCE:
        values.add_argument(f"--{axis}", type=float, default=REFERENCE[axis], help=NAMES[axis])

    item = commands.add_parser("preprocess", parents=[common], help="Build (or reuse) the corridor files of recordings")
    item.add_argument("recordings", nargs="+")
    item = commands.add_parser("calibrate", parents=[common], help="Score the parameter grid on one recording")
    item.add_argument("recording")
    item.add_argument("--output-dir", required=True)
    item.add_argument("--models", nargs="+", default=list(CALIBRATED), choices=CALIBRATED)
    item = commands.add_parser("verify", parents=[common, values], help="Compare grid predictions with a full run")
    item.add_argument("recording")
    item.add_argument("--models", nargs="+", default=list(CALIBRATED), choices=CALIBRATED)
    item = commands.add_parser("verify-designs", parents=[common],
                               help="verify every exported parameter set; writes a CSV")
    item.add_argument("recordings", nargs="+")
    item.add_argument("--calibration-dir", required=True)
    item.add_argument("--external", nargs="*", default=[])
    item.add_argument("--output", required=True)
    item = commands.add_parser("run", parents=[common, values], help="Run one model over every task")
    item.add_argument("recording")
    item.add_argument("--model", required=True, choices=tuple(CLASSES))
    item = commands.add_parser("export", parents=[common, values],
                               help="Run calibrated (or fixed) models and export for matched.py")
    item.add_argument("recordings", nargs="+")
    item.add_argument("--calibration-dir", help="Required except for --scheme fixed")
    item.add_argument("--scheme", choices=("cross", "in-sample", "external", "fixed"), required=True)
    item.add_argument("--source", help="Calibration recording for the external scheme")
    item.add_argument("--dt", type=float, default=DT_S, help="Time step and evaluation interval (fixed scheme only)")
    item.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    global SIGNAL_RULE
    SIGNAL_RULE = args.signal_rule
    if args.command == "export" and args.scheme != "fixed" and not args.calibration_dir:
        parser.error("--calibration-dir is required unless --scheme fixed")
    if args.command == "export" and args.scheme != "fixed" and args.dt != DT_S:
        parser.error("--dt applies to the fixed scheme only")

    if args.command == "preprocess":
        for recording in args.recordings:
            dl = loader(recording, parameters(REFERENCE, args.cache_dir), args.cache_dir, args.intersections)
            if dl.geo_loader.get_hash_str() != GEO_HASH:
                raise ValueError(f"Geometry hash {dl.geo_loader.get_hash_str()} differs from {GEO_HASH}")
            print(f"{recording}: geometry {GEO_HASH}, signal inputs {dl.SIGNAL_CACHE_VERSION}")
    elif args.command == "calibrate":
        calibrate(args.recording, args.output_dir, tuple(args.models), workers=args.workers,
                  cache_dir=args.cache_dir, nodes_csv=args.intersections)
    elif args.command == "verify":
        print(json.dumps(verify(args.recording, _values_from(args), tuple(args.models), args.cache_dir,
                                args.intersections), indent=2))
    elif args.command == "verify-designs":
        rows = verify_designs(args.calibration_dir, args.recordings, tuple(args.external), args.cache_dir,
                              args.intersections)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        worst = max(max(r["max_abs_vehicle_difference"], r["max_abs_count_difference"]) for r in rows)
        print(f"{len(rows)} checks, largest difference {worst}")
        if worst > 1e-9:
            raise SystemExit("grid predictions differ from the full runs")
    elif args.command == "run":
        print(run_full(args.recording, args.model, _values_from(args), args.cache_dir, args.intersections,
                       args.workers or 4))
    else:
        print(json.dumps(export(args.recordings, args.calibration_dir, args.scheme, args.output_dir,
                                args.cache_dir, args.intersections, args.workers or 4, args.source,
                                fixed_values=_values_from(args) if args.scheme == "fixed" else None,
                                dt_s=args.dt), indent=2))


if __name__ == "__main__":
    main()
