"""Uncertainty calculation respects paired differences and time aggregation."""

import math
import csv

from src.evaluation.cache_report import MODELS
from src.evaluation.paired_hac import _hac, analyze


def test_hac_constant_paired_difference_has_zero_uncertainty():
    mean, se, low, high = _hac([2.0] * 10, bandwidth=3)
    assert (mean, se, low, high) == (2.0, 0.0, 2.0, 2.0)


def test_hac_positive_serial_correlation_increases_standard_error():
    differences = [math.sin(i / 4) for i in range(200)]
    _, independent_se, _, _ = _hac(differences, bandwidth=0)
    _, correlated_se, _, _ = _hac(differences, bandwidth=4)
    assert correlated_se > independent_se


def test_paired_flow_omits_unobserved_terminal_boundary(tmp_path):
    matched = tmp_path / "matched.csv"
    fields = ["interval_start_s", "link_id", "link_length_m", "observed_vehicles",
              "downstream_flow_observed", "observed_downstream_flow_veh_h",
              *[f"{model}_{field}" for model in MODELS
                for field in ("vehicles", "downstream_flow_veh_h")]]
    with matched.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(4):
            for link in (1, 2):
                row = {"interval_start_s": index * 0.04, "link_id": link,
                       "link_length_m": 100, "observed_vehicles": 2,
                       "downstream_flow_observed": link == 1,
                       "observed_downstream_flow_veh_h": 360 if link == 1 else ""}
                for model in MODELS:
                    row[f"{model}_vehicles"] = 3 if model == "PW" else 2
                    row[f"{model}_downstream_flow_veh_h"] = 720 if model == "PW" else 360
                writer.writerow(row)

    output = tmp_path / "paired.csv"
    analyze(matched, output, bandwidth=1)
    with output.open(newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    density = next(row for row in comparisons if row["model_a"] == "CTM" and
                   row["model_b"] == "PW" and row["metric"] == "density_veh_km")
    flow = next(row for row in comparisons if row["model_a"] == "CTM" and
                row["model_b"] == "PW" and row["metric"] == "downstream_flow_veh_h")
    assert (density["n_links"], flow["n_links"]) == ("2", "1")
    assert float(flow["mean_abs_error_difference"]) == -360
