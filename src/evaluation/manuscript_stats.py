"""Paired squared-error comparisons on the primary matched sample (Tables 3–5).

Input is ``matched_evaluation.csv`` from ``matched.py``: one row per recording,
link, and non-overlapping interval, with all five models and the observation.

For each model pair and recording, the loss differential at interval start t
is ``d_t = e_A(t)^2 - e_B(t)^2``. Link scopes use one link; the ALL scope
averages the link differentials at the same t, so errors on adjacent links at
the same time stay paired instead of being treated as independent (the
cross-sectional average of Driscoll and Kraay, 1998). The mean of d_t equals
``MSE_A - MSE_B`` on the same rows, and its standard error uses a Bartlett
Newey–West long-run variance over consecutive intervals within one recording.
The default bandwidth is ``floor(4 (T / 100)^(2/9))`` lags of one interval
each, where T is the number of interval starts in the recording.

Recordings are temporally separate, so they are pooled without covariance
terms spanning them. ``POOLED_EQUAL_RECORDING`` (primary) gives each recording
weight 1/R; ``POOLED_ROW_WEIGHTED`` (sensitivity) weights recordings by their
number of matched link intervals. Pooled RMSEs use the same weights on each
recording's MSE, so a pooled RMSE gap and its test describe the same quantity.
p-values are two-sided normal approximations, not adjusted for the number of
model pairs.

Effect sizes reported with each test:

* the RMSE difference with the test's interval in RMSE units. Because
  ``RMSE_A - RMSE_B = (MSE_A - MSE_B) / (RMSE_A + RMSE_B)``, the MSE interval is
  divided by ``RMSE_A + RMSE_B``. The interval therefore excludes zero exactly
  when p < 0.05; it treats the sum of the two RMSEs as fixed;
* the RMSE difference relative to model B's RMSE;
* the MAE difference ``|e_A| - |e_B|``, with its own interval and p-value from
  the same construction. Its pooled value equals the difference of the pooled
  MAEs in Tables 6 and 7.
"""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("ctm", "pq", "sq", "ltm", "pw")
METRICS = ("density_veh_km", "flow_veh_h")
WEIGHTINGS = ("POOLED_EQUAL_RECORDING", "POOLED_ROW_WEIGHTED")
Z_95 = 1.959963984540054  # two-sided 5% normal quantile; intervals and "favours" use the same value


def newey_west_lags(n_times):
    """Rule-of-thumb Bartlett bandwidth (lags) for ``n_times`` observations."""
    return int(math.floor(4 * (n_times / 100) ** (2 / 9)))


def hac_mean(values, bandwidth):
    """Return a mean and Bartlett Newey–West standard error."""
    values = np.asarray(values, dtype=float)
    if bandwidth < 0 or values.ndim != 1 or len(values) <= bandwidth + 1 or not np.isfinite(values).all():
        raise ValueError("Need more finite timestamps than the HAC bandwidth")
    mean = float(values.mean())
    centered = values - mean
    long_run_variance = float(np.dot(centered, centered) / len(values))
    for lag in range(1, bandwidth + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / len(values))
        long_run_variance += 2 * (1 - lag / (bandwidth + 1)) * covariance
    return mean, math.sqrt(max(0, long_run_variance) / len(values))


def two_sided_p(mean, se):
    """Two-sided normal p-value; a nonzero effect with zero standard error gives 0."""
    z = abs(mean / se) if se > 0 else (math.inf if mean else 0.0)
    return math.erfc(z / math.sqrt(2)), z


def holm(p_values):
    """Holm–Bonferroni adjusted p-values, in the input order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _recording_arrays(frame, metrics=METRICS):
    """Return (starts, links, step, {metric: {model: error matrix [time, link]}})."""
    links = sorted(frame.link_id.unique().tolist())
    starts = np.sort(frame.interval_start_s.unique())
    counts = frame.groupby("interval_start_s").link_id.agg(["size", "nunique"])
    if not ((counts["size"] == len(links)) & (counts["nunique"] == len(links))).all():
        raise ValueError("Each interval start needs exactly one row for every link")
    durations = (frame.interval_end_s - frame.interval_start_s).unique()
    if len(durations) != 1:
        raise ValueError("All intervals in a recording must have the same length")
    step = float(durations[0])
    if len(starts) > 1 and not np.allclose(np.diff(starts), step, atol=1e-7):
        raise ValueError("Interval starts must be consecutive and non-overlapping for HAC lags")
    frame = frame.sort_values(["interval_start_s", "link_id"])
    shape = (len(starts), len(links))
    errors = {}
    for metric in metrics:
        truth = frame[f"observed_{metric}"].to_numpy(dtype=float).reshape(shape)
        errors[metric] = {model: frame[f"{model}_{metric}"].to_numpy(dtype=float).reshape(shape) - truth
                          for model in MODELS}
    return starts, links, step, errors


def loss_series(errors_a, errors_b):
    """Link-averaged squared and absolute errors of two models at each interval start."""
    return {"sq_a": (errors_a ** 2).mean(axis=1), "sq_b": (errors_b ** 2).mean(axis=1),
            "abs_a": np.abs(errors_a).mean(axis=1), "abs_b": np.abs(errors_b).mean(axis=1),
            "n_times": errors_a.shape[0], "n_rows": errors_a.size}


def estimate(series, weights, bandwidths):
    """Weighted paired estimates over independent recordings.

    ``series`` holds one ``loss_series`` result per recording, ``weights`` the
    recording weights (summing to one), and ``bandwidths`` the HAC lags used in
    each recording.
    """
    weights = np.asarray(weights, dtype=float)

    def combine(values):
        means, errors = zip(*(hac_mean(value, lags) for value, lags in zip(values, bandwidths)))
        return float(np.dot(weights, means)), float(np.sqrt(np.dot(weights ** 2, np.square(errors))))

    mse_a = float(np.dot(weights, [s["sq_a"].mean() for s in series]))
    mse_b = float(np.dot(weights, [s["sq_b"].mean() for s in series]))
    rmse_a, rmse_b = math.sqrt(mse_a), math.sqrt(mse_b)
    mse_difference, mse_se = combine([s["sq_a"] - s["sq_b"] for s in series])
    rmse_se = mse_se / (rmse_a + rmse_b) if rmse_a + rmse_b > 0 else math.nan
    mae_difference, mae_se = combine([s["abs_a"] - s["abs_b"] for s in series])
    return {"mse_a": mse_a, "mse_b": mse_b, "mse_difference": mse_difference, "mse_se": mse_se,
            "rmse_a": rmse_a, "rmse_b": rmse_b, "rmse_se": rmse_se,
            "mae_a": float(np.dot(weights, [s["abs_a"].mean() for s in series])),
            "mae_b": float(np.dot(weights, [s["abs_b"].mean() for s in series])),
            "mae_difference": mae_difference, "mae_se": mae_se}


def _row(recording, weighting, scope, metric, a, b, n_times, n_rows, step, bandwidth, values):
    mean, se = values["mse_difference"], values["mse_se"]
    p, z = two_sided_p(mean, se)
    rmse_difference = values["rmse_a"] - values["rmse_b"]
    mae_p, _ = two_sided_p(values["mae_difference"], values["mae_se"])
    return {"recording": recording, "weighting": weighting, "scope": scope, "metric": metric,
            "model_a": a, "model_b": b, "n_interval_starts": n_times, "n_matched_link_intervals": n_rows,
            "interval_s": step, "bandwidth_lags": bandwidth,
            "bandwidth_s": None if bandwidth is None else bandwidth * step,
            "rmse_a": values["rmse_a"], "rmse_b": values["rmse_b"],
            "rmse_difference_a_minus_b": rmse_difference,
            "mse_difference_a_minus_b": mean, "standard_error": se,
            "ci95_low": mean - Z_95 * se, "ci95_high": mean + Z_95 * se,
            "two_sided_normal_p": p,
            "favours": "none (p >= 0.05)" if not z > Z_95 else (b if mean > 0 else a),
            "rmse_difference_se": values["rmse_se"],
            "rmse_difference_ci95_low": rmse_difference - Z_95 * values["rmse_se"],
            "rmse_difference_ci95_high": rmse_difference + Z_95 * values["rmse_se"],
            "relative_rmse_difference": rmse_difference / values["rmse_b"] if values["rmse_b"] > 0 else math.nan,
            "mae_a": values["mae_a"], "mae_b": values["mae_b"],
            "mae_difference_a_minus_b": values["mae_difference"], "mae_difference_se": values["mae_se"],
            "mae_difference_ci95_low": values["mae_difference"] - Z_95 * values["mae_se"],
            "mae_difference_ci95_high": values["mae_difference"] + Z_95 * values["mae_se"],
            "mae_difference_p": mae_p}


def compute(frame, bandwidth=None):
    """Return per-recording and pooled paired tests for every model pair, link, and metric."""
    recordings = sorted(frame.recording.unique().tolist())
    if not recordings:
        raise ValueError("No matched rows")
    rows, collected, link_sets, meta = [], {}, set(), {}
    for recording in recordings:
        starts, links, step, errors = _recording_arrays(frame[frame.recording == recording])
        link_sets.add(tuple(links))
        lags = newey_west_lags(len(starts)) if bandwidth is None else bandwidth
        meta[recording] = (step, lags)
        scopes = [("ALL", slice(None))] + [(f"Link {link}", [index]) for index, link in enumerate(links)]
        for metric in METRICS:
            for a, b in itertools.combinations(MODELS, 2):
                for scope, columns in scopes:
                    series = loss_series(errors[metric][a][:, columns], errors[metric][b][:, columns])
                    collected.setdefault((scope, metric, a, b), []).append((recording, series))
                    rows.append(_row(recording, "recording", scope, metric, a, b, series["n_times"],
                                     series["n_rows"], step, lags, estimate([series], [1.0], [lags])))
    if len(link_sets) != 1:
        raise ValueError("Every recording must contain the same links")
    if len(recordings) > 1:
        steps = {step for step, _ in meta.values()}
        common_lags = {lags for _, lags in meta.values()}
        pooled_lags = next(iter(common_lags)) if len(common_lags) == 1 else None
        for weighting in WEIGHTINGS:
            for (scope, metric, a, b), items in collected.items():
                series = [s for _, s in items]
                n_rows = np.array([s["n_rows"] for s in series], dtype=float)
                weights = (np.full(len(series), 1 / len(series)) if weighting == "POOLED_EQUAL_RECORDING"
                           else n_rows / n_rows.sum())
                values = estimate(series, weights, [meta[recording][1] for recording, _ in items])
                rows.append(_row(weighting, weighting.lower(), scope, metric, a, b,
                                 sum(s["n_times"] for s in series), int(n_rows.sum()),
                                 next(iter(steps)) if len(steps) == 1 else None, pooled_lags, values))
    return pd.DataFrame(rows)


def analyze(matched_csv, output_csv, bandwidth=None):
    """Write per-recording and pooled paired tests for every model pair, link, and metric."""
    result = compute(pd.read_csv(matched_csv), bandwidth)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return len(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched_csv", type=Path, help="matched_evaluation.csv from src.evaluation.matched")
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--bandwidth", type=int, default=None,
                        help="Bartlett lags in intervals; default floor(4 (T/100)^(2/9)) per recording")
    args = parser.parse_args()
    print(f"Wrote {analyze(args.matched_csv, args.output_csv, args.bandwidth)} comparisons")


if __name__ == "__main__":
    main()
