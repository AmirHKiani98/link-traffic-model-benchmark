"""Paired Newey-West intervals for overlapping, matched link/time errors.

All links at a timestamp are averaged before estimating serial dependence.
Only timestamps with every matched link are used so the link mix is fixed.
"""

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

from src.evaluation.cache_report import MODELS


def _hac(differences, bandwidth):
    n = len(differences)
    mean = sum(differences) / n
    centered = [value - mean for value in differences]
    long_run_var = sum(value * value for value in centered) / n
    for lag in range(1, min(bandwidth, n - 1) + 1):
        covariance = sum(centered[i] * centered[i - lag] for i in range(lag, n)) / n
        long_run_var += 2 * (1 - lag / (bandwidth + 1)) * covariance
    se = math.sqrt(max(0.0, long_run_var) / n)
    return mean, se, mean - 1.96 * se, mean + 1.96 * se


def analyze(matched_csv, output_csv, bandwidth=125):
    by_time = defaultdict(list)
    links = set()
    with Path(matched_csv).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            by_time[float(row["interval_start_s"])].append(row)
            links.add(row["link_id"])
    complete = [(time, rows) for time, rows in sorted(by_time.items())
                if {row["link_id"] for row in rows} == links]
    if any(abs(complete[index][0] - complete[index - 1][0] - 0.04) > 1e-6
           for index in range(1, len(complete))):
        raise ValueError("Complete timestamps must lie on an uninterrupted 0.04-second grid for HAC lags")
    if len(complete) <= bandwidth + 1:
        raise ValueError("Not enough complete timestamps for the chosen HAC bandwidth")
    flow_complete = [(time, [row for row in rows
                             if row.get("downstream_flow_observed", "True") == "True"])
                     for time, rows in complete]
    flow_links = {row["link_id"] for row in flow_complete[0][1]}
    if not flow_links or any({row["link_id"] for row in rows} != flow_links
                             for _, rows in flow_complete):
        raise ValueError("Flow observations must cover the same links at every complete timestamp")
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model_a", "model_b", "metric", "n_times", "n_links",
                                                   "bandwidth_steps", "mean_abs_error_difference",
                                                   "standard_error", "ci95_low", "ci95_high"])
        writer.writeheader()
        for a, b in itertools.combinations(MODELS, 2):
            for metric, observed, predicted in (
                ("density_veh_km", "observed_vehicles", "vehicles"),
                ("downstream_flow_veh_h", "observed_downstream_flow_veh_h", "downstream_flow_veh_h"),
            ):
                metric_complete = flow_complete if metric == "downstream_flow_veh_h" else complete
                differences = []
                for _, rows in metric_complete:
                    per_link = []
                    for row in rows:
                        truth = float(row[observed])
                        left = float(row[f"{a}_{predicted}"])
                        right = float(row[f"{b}_{predicted}"])
                        multiplier = 1000 / float(row["link_length_m"]) if metric == "density_veh_km" else 1
                        per_link.append((abs(left - truth) - abs(right - truth)) * multiplier)
                    differences.append(sum(per_link) / len(per_link))
                mean, se, low, high = _hac(differences, bandwidth)
                writer.writerow({"model_a": a, "model_b": b, "metric": metric,
                                 "n_times": len(metric_complete),
                                 "n_links": len(flow_links) if metric == "downstream_flow_veh_h" else len(links),
                                 "bandwidth_steps": bandwidth,
                                 "mean_abs_error_difference": mean, "standard_error": se,
                                 "ci95_low": low, "ci95_high": high})
    return len(complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matched_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--bandwidth", type=int, default=125,
                        help="Lag count on the 0.04-second trajectory grid; 125 is five seconds")
    args = parser.parse_args()
    print(f"Compared {analyze(args.matched_csv, args.output_csv, args.bandwidth)} complete timestamps")


if __name__ == "__main__":
    main()
