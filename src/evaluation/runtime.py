"""Runtime of one simulation and of the calibration sweep.

All timings use one recording, one machine, and stated process counts. Model
outputs are computed but not written, so file input/output is excluded.

* **Preparation**: building the one-step tasks of a model from the cached
  preprocessed files (trajectories already reduced to cell counts, boundary
  counts, and signal states).
* **Evaluation run**: the one-step predictions on the scored link intervals
  (links 1–4, non-overlapping intervals). This is one simulation in the sense
  of Tables 6 and 7 and the work done for each calibration grid point.
* **Full run**: one-step predictions starting at every trajectory frame
  (0.04 s) on every link, as ``TrafficModel.run_with_multiprocessing`` does,
  in one process and with a process pool (pool start-up included).
* **Calibration sweep**: every grid point of a model on the recording. The
  single-process cost is estimated from the mean time of a random sample of
  grid points times the number of points; the wall time with a process pool is
  measured.

Parallelism uses separate processes (``multiprocessing``), not threads.
"""

import argparse
import json
import os
import platform
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from src.evaluation import grid_calibration as g


MODELS = ("ctm", "pq", "sq", "ltm", "pw")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment(processes):
    import numpy
    return {"cpu": cpu_model(), "logical_cpus": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "numpy": numpy.__version__,
            "pool_processes": processes, "thread_variables": {name: os.environ.get(name) for name in THREAD_VARIABLES}}


def selected_values(parameters_json, recording):
    """Parameter values of every model for ``recording`` from an export ``parameters.json``."""
    models = json.loads(Path(parameters_json).read_text(encoding="utf-8"))["recordings"][recording]
    return {model: {axis: float(item[g.NAMES[axis]]) for axis in ("uf", "w", "kj", "q")}
            for model, item in models.items()}


def timed(function, repeats):
    """Return (median, min, max) wall time in seconds over ``repeats`` calls."""
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        times.append(time.perf_counter() - started)
    return statistics.median(times), min(times), max(times)


def full_tasks(recording, model, values, cache_dir=".cache", nodes_csv="traffic_lights.csv"):
    """Return the one-step tasks of a full run and the seconds spent preparing them."""
    dl = g.loader(recording, g.parameters(values, cache_dir), cache_dir, nodes_csv)
    location, date, time_range = g.split_recording(recording)
    started = time.perf_counter()
    dl.prepare(g.CLASSES[model].__name__, location, date, time_range)
    return dl.tasks, time.perf_counter() - started


def run_serial(model, tasks):
    run = g.CLASSES[model].run
    for task in tasks:
        run(task)


def run_pool(model, tasks, processes, batch_size=50000):
    """Process pool as in ``TrafficModel.run_with_multiprocessing``, without writing results."""
    with Pool(processes=processes) as pool:
        for start in range(0, len(tasks), batch_size):
            pool.map(g.CLASSES[model].run, tasks[start:start + batch_size])


def _pause(seconds):
    time.sleep(seconds)
    return os.getpid()


def sweep_estimate(seconds_per_point, grid_points):
    """Single-process sweep estimate from sampled per-point times."""
    mean = statistics.fmean(seconds_per_point)
    return {"sampled_points": len(seconds_per_point), "seconds_per_point_mean": mean,
            "seconds_per_point_min": min(seconds_per_point), "seconds_per_point_max": max(seconds_per_point),
            "single_process_estimate_s": mean * grid_points}


def benchmark(recording, parameters_json, output_dir, processes=28, repeats=3, eval_repeats=7, sample_points=40,
              seed=20261209, cache_dir=".cache", nodes_csv="traffic_lights.csv", models=MODELS):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values = selected_values(parameters_json, recording)
    rows = []

    def add(model, measure, n_processes, n_predictions, n_repeats, result, note=""):
        median, low, high = result
        rows.append({"recording": recording, "model": model.upper(), "measure": measure, "processes": n_processes,
                     "predictions": n_predictions, "repeats": n_repeats, "median_s": median, "min_s": low,
                     "max_s": high, "ms_per_prediction": 1000 * median / n_predictions if n_predictions else None,
                     "note": note})
        pd.DataFrame(rows).to_csv(output_dir / "runtime.csv", index=False)
        print(f"{model} {measure} p={n_processes}: {median:.3f} s", flush=True)

    started = time.perf_counter()
    problem = g.GridProblem(recording, models, cache_dir=cache_dir, nodes_csv=nodes_csv)
    preparation = time.perf_counter() - started
    add("all", "calibration preparation (grid tasks and parameter-dependent inputs)", 1, None, 1,
        (preparation, preparation, preparation), "shared by all models; from cached preprocessed files")
    for model in models:
        tasks = problem.tasks[model]
        add(model, "evaluation run", 1, len(tasks), eval_repeats,
            timed(lambda: list(problem.predictions(model, values[model])), eval_repeats),
            "scored link intervals, cross-fitted parameters")

    for model in models:
        tasks, prepared = full_tasks(recording, model, values[model], cache_dir, nodes_csv)
        add(model, "full run preparation", 1, len(tasks), 1, (prepared, prepared, prepared),
            "tasks from cached preprocessed files")
        add(model, "full run", 1, len(tasks), repeats, timed(lambda: run_serial(model, tasks), repeats))
        add(model, "full run", processes, len(tasks), repeats,
            timed(lambda: run_pool(model, tasks, processes), repeats), "pool start-up included")

    sweep_rows = []
    rng = random.Random(seed)
    with ProcessPoolExecutor(max_workers=processes, initializer=g._init_worker, initargs=(problem,)) as pool:
        started = time.perf_counter()
        list(pool.map(_pause, [0.2] * (processes * 2)))
        startup = time.perf_counter() - started
        for model in (model for model in models if model in g.AXES):
            points = g.grid_points(model)
            sample = rng.sample(points, min(sample_points, len(points)))
            per_point = []
            for point in sample:
                begun = time.perf_counter()
                problem.score(model, point)
                per_point.append(time.perf_counter() - begun)
            jobs = [(model, point) for point in points]
            begun = time.perf_counter()
            results = list(pool.map(g._evaluate, jobs, chunksize=max(1, len(jobs) // (processes * 8))))
            wall = time.perf_counter() - begun
            if any(result["error"] for result in results):
                raise RuntimeError(f"{model}: invalid grid points during the timed sweep")
            sweep_rows.append({"recording": recording, "model": model.upper(), "grid_points": len(points),
                               "predictions_per_point": len(problem.tasks[model]),
                               **sweep_estimate(per_point, len(points)),
                               "pool_processes": processes, "pool_wall_s": wall,
                               "pool_startup_s": startup,
                               "speedup": sweep_estimate(per_point, len(points))["single_process_estimate_s"] / wall})
            pd.DataFrame(sweep_rows).to_csv(output_dir / "calibration_sweep.csv", index=False)
            print(f"{model} sweep: {len(points)} points, {wall:.1f} s with {processes} processes", flush=True)

    (output_dir / "runtime_environment.json").write_text(json.dumps(
        {**environment(processes), "recording": recording, "parameters": str(parameters_json),
         "scored_link_intervals": len(problem.observed), "repeats": repeats, "evaluation_repeats": eval_repeats,
         "sampled_grid_points": sample_points, "seed": seed}, indent=2), encoding="utf-8")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--parameters", type=Path, required=True, help="export parameters.json (cross-fitted)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=28)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sample-points", type=int, default=40)
    parser.add_argument("--cache-dir", default=".cache")
    parser.add_argument("--intersections", default="traffic_lights.csv")
    args = parser.parse_args()
    benchmark(args.recording, args.parameters, args.output_dir, args.processes, args.repeats,
              sample_points=args.sample_points, cache_dir=args.cache_dir, nodes_csv=args.intersections)


if __name__ == "__main__":
    main()
