"""Robustness of the paired tests in Tables 3–5.

Input is the ``matched_evaluation.csv`` used by ``manuscript_stats``. All
results use the pooled, equal-recording-weight construction of that module
unless stated otherwise. PQ and SQ give identical predictions on the matched
rows of the calibrated designs, so SQ is omitted from the distinct pairs.

Outputs (CSV):

* ``effect_sizes.csv``: pooled ALL-link effect sizes for every distinct pair:
  MAE and RMSE differences with 95% intervals, in the reported units and in
  vehicles (link vehicles for density, departures per interval for flow),
  Holm-adjusted p-values, and the mean observed values (equal recording
  weights) for scale.
* ``bandwidth_sensitivity.csv`` and ``bandwidth_summary.csv``: the tests with
  Bartlett bandwidths from 0 to 24 lags, and which conclusions differ from the
  reported bandwidth.
* ``correlation_diagnostics.csv``: per recording and pair, autocorrelations of
  the ALL loss differential, correlations between links of the loss
  differential at the same interval, and the standard error under three
  alternative constructions relative to the reported one.
* ``error_correlation.csv``: per recording and model, correlations of the
  prediction errors between adjacent links at the same interval and between
  consecutive intervals on the same link.
* ``bootstrap.csv``: moving-block bootstrap intervals for the pooled ALL-link
  differences, resampling interval starts with all links together.
* ``holm.csv``: Holm-adjusted p-values for the 30 tests of Tables 3–5 and for
  the 60 tests between distinct pairs.
"""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.manuscript_stats import (METRICS, MODELS, _recording_arrays, compute, estimate,
                                             Z_95, hac_mean, holm, loss_series, newey_west_lags, two_sided_p)


PAIRS = (("ctm", "pq"), ("ctm", "ltm"), ("ctm", "pw"), ("pq", "ltm"), ("pq", "pw"), ("ltm", "pw"))
TABLE_PAIRS = (("ctm", "pq"), ("ctm", "ltm"), ("ctm", "pw"))
BANDWIDTHS = (0, 2, 4, 8, 12, 24)
BLOCK_LENGTHS = (6, 12, 24)
VEHICLE_METRICS = {"density_veh_km": "link_vehicles", "flow_veh_h": "boundary_count"}
PRIMARY = "POOLED_EQUAL_RECORDING"


def _distinct(tests):
    keep = np.zeros(len(tests), dtype=bool)
    for a, b in PAIRS:
        keep |= (tests.model_a == a).to_numpy() & (tests.model_b == b).to_numpy()
    return tests[keep]


def _arrays(frame, metrics=METRICS):
    return {recording: _recording_arrays(frame[frame.recording == recording], metrics)
            for recording in sorted(frame.recording.unique())}


def _pooled_all(arrays, metric, a, b):
    """Pooled equal-weight ALL-link estimate for one pair and metric."""
    series, lags = [], []
    for starts, _, _, errors in arrays.values():
        series.append(loss_series(errors[metric][a], errors[metric][b]))
        lags.append(newey_west_lags(len(starts)))
    return estimate(series, np.full(len(series), 1 / len(series)), lags)


def holm_table(tests):
    """Holm adjustment over the Table 3–5 family and over all distinct pairs."""
    pooled = _distinct(tests[tests.recording == PRIMARY]).copy()
    pooled["in_tables_3_5"] = [(a, b) in TABLE_PAIRS for a, b in zip(pooled.model_a, pooled.model_b)]
    pooled["holm_p_distinct_pairs"] = holm(pooled.two_sided_normal_p)
    pooled["holm_p_tables_3_5"] = np.nan
    mask = pooled.in_tables_3_5.to_numpy()
    pooled.loc[mask, "holm_p_tables_3_5"] = holm(pooled.loc[mask, "two_sided_normal_p"])
    columns = ["scope", "metric", "model_a", "model_b", "in_tables_3_5", "mse_difference_a_minus_b",
               "two_sided_normal_p", "holm_p_tables_3_5", "holm_p_distinct_pairs", "favours"]
    return pooled[columns].reset_index(drop=True)


def effect_sizes(frame, tests, holm_rows):
    """Pooled ALL-link effect sizes for every distinct pair, also in vehicles."""
    vehicles = _arrays(frame, tuple(VEHICLE_METRICS.values()))
    observed = {column: float(frame.groupby("recording")[f"observed_{column}"].mean().mean())
                for column in list(METRICS) + list(VEHICLE_METRICS.values())}
    pooled = _distinct(tests[(tests.recording == PRIMARY) & (tests.scope == "ALL")])
    rows = []
    for record in pooled.itertuples():
        unit = VEHICLE_METRICS[record.metric]
        counts = _pooled_all(vehicles, unit, record.model_a, record.model_b)
        adjusted = holm_rows[(holm_rows.scope == "ALL") & (holm_rows.metric == record.metric) &
                             (holm_rows.model_a == record.model_a) & (holm_rows.model_b == record.model_b)].iloc[0]
        count_p, _ = two_sided_p(counts["mae_difference"], counts["mae_se"])
        rows.append({"metric": record.metric, "model_a": record.model_a, "model_b": record.model_b,
                     "n_interval_starts": record.n_interval_starts,
                     "n_matched_link_intervals": record.n_matched_link_intervals,
                     "observed_mean": observed[record.metric],
                     "mae_a": record.mae_a, "mae_b": record.mae_b,
                     "mae_difference_a_minus_b": record.mae_difference_a_minus_b,
                     "mae_difference_ci95_low": record.mae_difference_ci95_low,
                     "mae_difference_ci95_high": record.mae_difference_ci95_high,
                     "mae_difference_p": record.mae_difference_p,
                     "rmse_a": record.rmse_a, "rmse_b": record.rmse_b,
                     "rmse_difference_a_minus_b": record.rmse_difference_a_minus_b,
                     "rmse_difference_ci95_low": record.rmse_difference_ci95_low,
                     "rmse_difference_ci95_high": record.rmse_difference_ci95_high,
                     "relative_rmse_difference": record.relative_rmse_difference,
                     "mse_test_p": record.two_sided_normal_p,
                     "holm_p_distinct_pairs": adjusted.holm_p_distinct_pairs,
                     "vehicle_unit": "vehicles on the link" if unit == "link_vehicles" else "departures per interval",
                     "observed_vehicle_mean": observed[unit],
                     "vehicle_mae_a": counts["mae_a"], "vehicle_mae_b": counts["mae_b"],
                     "vehicle_mae_difference_a_minus_b": counts["mae_difference"],
                     "vehicle_mae_difference_ci95_low": counts["mae_difference"] - Z_95 * counts["mae_se"],
                     "vehicle_mae_difference_ci95_high": counts["mae_difference"] + Z_95 * counts["mae_se"],
                     "vehicle_mae_difference_p": count_p,
                     "favours": record.favours})
    return pd.DataFrame(rows)


def bandwidth_sensitivity(frame, bandwidths=BANDWIDTHS):
    """Pooled tests for each fixed bandwidth, plus the reported rule-of-thumb bandwidth."""
    rows = []
    for bandwidth in (None,) + tuple(bandwidths):
        tests = _distinct(compute(frame, bandwidth))
        tests = tests[tests.recording == PRIMARY]
        for record in tests.itertuples():
            rows.append({"bandwidth": "reported" if bandwidth is None else bandwidth,
                         "bandwidth_lags": record.bandwidth_lags, "bandwidth_s": record.bandwidth_s,
                         "scope": record.scope, "metric": record.metric, "model_a": record.model_a,
                         "model_b": record.model_b, "standard_error": record.standard_error,
                         "two_sided_normal_p": record.two_sided_normal_p, "favours": record.favours})
    long = pd.DataFrame(rows)
    key = ["scope", "metric", "model_a", "model_b"]
    reported = long[long.bandwidth == "reported"].set_index(key)
    long = long.join(reported[["standard_error", "favours"]].rename(
        columns={"standard_error": "reported_standard_error", "favours": "reported_favours"}), on=key)
    long["standard_error_ratio"] = long.standard_error / long.reported_standard_error
    long["conclusion_changed"] = long.favours != long.reported_favours
    return long


def bandwidth_summary(long):
    rows = []
    for bandwidth, part in long[long.bandwidth != "reported"].groupby("bandwidth", sort=False):
        changed = part[part.conclusion_changed]
        rows.append({"bandwidth_lags": bandwidth, "bandwidth_s": part.bandwidth_s.iloc[0], "tests": len(part),
                     "significant": int((part.favours != "none (p >= 0.05)").sum()),
                     "conclusions_changed": len(changed),
                     "all_link_conclusions_changed": int((changed.scope == "ALL").sum()),
                     "standard_error_ratio_min": part.standard_error_ratio.min(),
                     "standard_error_ratio_max": part.standard_error_ratio.max(),
                     "changed": "; ".join(f"{r.model_a}-{r.model_b} {r.metric} {r.scope}: {r.reported_favours} -> "
                                          f"{r.favours} (p = {r.two_sided_normal_p:.3f})"
                                          for r in changed.itertuples())})
    return pd.DataFrame(rows)


def _cross_link_correlations(matrix):
    """Correlations between link columns, skipping links whose values do not vary."""
    varying = [j for j in range(matrix.shape[1]) if np.std(matrix[:, j]) > 0]
    return np.array([np.corrcoef(matrix[:, i], matrix[:, j])[0, 1]
                     for i, j in itertools.combinations(varying, 2)])


def _autocorrelation(values, lag):
    centered = values - values.mean()
    denominator = float(np.dot(centered, centered))
    return float(np.dot(centered[lag:], centered[:-lag]) / denominator) if denominator > 0 else math.nan


def correlation_diagnostics(frame, max_lag=8):
    """Serial and cross-link dependence of the loss differentials, and its effect on the standard error."""
    rows = []
    for recording, (starts, links, step, errors) in _arrays(frame).items():
        lags = newey_west_lags(len(starts))
        for metric in METRICS:
            for a, b in PAIRS:
                differential = errors[metric][a] ** 2 - errors[metric][b] ** 2
                average = differential.mean(axis=1)
                _, reported = hac_mean(average, lags)
                _, no_serial = hac_mean(average, 0)
                independent_rows = differential.ravel().std() / math.sqrt(differential.size)
                independent_links = math.sqrt(sum(hac_mean(differential[:, j], lags)[1] ** 2
                                                  for j in range(len(links)))) / len(links)
                cross = _cross_link_correlations(differential)
                row = {"recording": recording, "metric": metric, "model_a": a, "model_b": b,
                       "n_interval_starts": len(starts), "bandwidth_lags": lags,
                       "links_with_identical_predictions": int(sum(not np.any(differential[:, j])
                                                                   for j in range(len(links))))}
                row.update({f"autocorrelation_lag_{lag}": _autocorrelation(average, lag)
                            for lag in range(1, max_lag + 1)})
                row.update({"cross_link_correlation_mean": float(np.mean(cross)) if cross.size else math.nan,
                            "cross_link_correlation_min": float(np.min(cross)) if cross.size else math.nan,
                            "cross_link_correlation_max": float(np.max(cross)) if cross.size else math.nan,
                            "reported_standard_error": reported,
                            "ratio_no_serial_correction": no_serial / reported if reported else math.nan,
                            "ratio_independent_link_intervals": independent_rows / reported if reported else math.nan,
                            "ratio_independent_links": independent_links / reported if reported else math.nan})
                rows.append(row)
    return pd.DataFrame(rows)


def error_correlation(frame):
    """Correlation of each model's errors between adjacent links and between consecutive intervals."""
    rows = []
    for recording, (starts, links, step, errors) in _arrays(frame).items():
        for metric in METRICS:
            for model in MODELS:
                matrix = errors[metric][model]
                adjacent = [np.corrcoef(matrix[:, j], matrix[:, j + 1])[0, 1] for j in range(len(links) - 1)]
                serial = [_autocorrelation(matrix[:, j], 1) for j in range(len(links))]
                rows.append({"recording": recording, "metric": metric, "model": model,
                             "adjacent_link_correlation_mean": float(np.mean(adjacent)),
                             "adjacent_link_correlation_min": float(np.min(adjacent)),
                             "adjacent_link_correlation_max": float(np.max(adjacent)),
                             "lag_1_autocorrelation_mean": float(np.mean(serial))})
    return pd.DataFrame(rows)


def _block_indices(rng, n_times, block, reps):
    n_blocks = math.ceil(n_times / block)
    starts = rng.integers(0, n_times - block + 1, size=(reps, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n_times]


def block_bootstrap(frame, tests, block_lengths=BLOCK_LENGTHS, reps=9999, seed=20261209):
    """Moving-block bootstrap of the pooled ALL-link differences (equal recording weights)."""
    arrays = _arrays(frame)
    pooled = _distinct(tests[(tests.recording == PRIMARY) & (tests.scope == "ALL")]).set_index(
        ["metric", "model_a", "model_b"])
    steps = {step for _, _, step, _ in arrays.values()}
    step = next(iter(steps)) if len(steps) == 1 else math.nan
    rows = []
    for block in block_lengths:
        rng = np.random.default_rng([seed, block])
        draws = {}
        for recording, (starts, links, _, errors) in arrays.items():
            index = _block_indices(rng, len(starts), block, reps)
            for metric in METRICS:
                for model in MODELS:
                    squared = (errors[metric][model] ** 2).mean(axis=1)
                    absolute = np.abs(errors[metric][model]).mean(axis=1)
                    draws.setdefault((metric, model, "sq"), []).append(squared[index].mean(axis=1))
                    draws.setdefault((metric, model, "abs"), []).append(absolute[index].mean(axis=1))
        mean = {key: np.mean(values, axis=0) for key, values in draws.items()}
        for metric in METRICS:
            for a, b in PAIRS:
                reference = pooled.loc[(metric, a, b)]
                statistics = {
                    "mse": (mean[(metric, a, "sq")] - mean[(metric, b, "sq")], reference.mse_difference_a_minus_b,
                            reference.standard_error, reference.two_sided_normal_p),
                    "rmse": (np.sqrt(mean[(metric, a, "sq")]) - np.sqrt(mean[(metric, b, "sq")]),
                             reference.rmse_difference_a_minus_b, reference.rmse_difference_se,
                             reference.two_sided_normal_p),
                    "mae": (mean[(metric, a, "abs")] - mean[(metric, b, "abs")], reference.mae_difference_a_minus_b,
                            reference.mae_difference_se, reference.mae_difference_p)}
                for statistic, (sample, estimate_value, hac_se, hac_p) in statistics.items():
                    low, high = np.quantile(sample, [0.025, 0.975])
                    excludes_zero = bool(low > 0 or high < 0)
                    rows.append({"block_intervals": block, "block_s": block * step, "reps": reps,
                                 "metric": metric, "model_a": a, "model_b": b, "statistic": f"{statistic}_difference",
                                 "estimate": estimate_value, "bootstrap_se": float(sample.std(ddof=1)),
                                 "hac_se": hac_se, "se_ratio_bootstrap_to_hac": float(sample.std(ddof=1)) / hac_se
                                 if hac_se else math.nan,
                                 "percentile_ci95_low": float(low), "percentile_ci95_high": float(high),
                                 "bootstrap_excludes_zero": excludes_zero, "hac_p": hac_p,
                                 "agrees_with_hac_test": excludes_zero == (hac_p < 0.05)})
    return pd.DataFrame(rows)


def build(matched_csv, output_dir, reps=9999):
    frame = pd.read_csv(matched_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tests = compute(frame)
    holm_rows = holm_table(tests)
    holm_rows.to_csv(output_dir / "holm.csv", index=False)
    effect_sizes(frame, tests, holm_rows).to_csv(output_dir / "effect_sizes.csv", index=False)
    long = bandwidth_sensitivity(frame)
    long.to_csv(output_dir / "bandwidth_sensitivity.csv", index=False)
    bandwidth_summary(long).to_csv(output_dir / "bandwidth_summary.csv", index=False)
    correlation_diagnostics(frame).to_csv(output_dir / "correlation_diagnostics.csv", index=False)
    error_correlation(frame).to_csv(output_dir / "error_correlation.csv", index=False)
    block_bootstrap(frame, tests, reps=reps).to_csv(output_dir / "bootstrap.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matched_csv", type=Path, help="matched_evaluation.csv from src.evaluation.matched")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=9999, help="bootstrap replications per block length")
    args = parser.parse_args()
    print(f"Wrote {build(args.matched_csv, args.output_dir, args.reps)}")


if __name__ == "__main__":
    main()
