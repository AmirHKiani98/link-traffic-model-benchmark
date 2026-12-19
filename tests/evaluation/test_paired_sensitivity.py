"""Robustness checks of the paired tests."""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.evaluation import paired_sensitivity as ps
from src.evaluation.manuscript_stats import MODELS, compute

LENGTHS = {1: 120.0, 2: 100.0, 3: 145.0, 4: 108.0}


def _frame(seed=1, identical=("pq", "sq", "ltm"), n_times=(60, 70)):
    rng = np.random.default_rng(seed)
    rows = []
    for recording, count in zip(("first", "second"), n_times):
        for index in range(count):
            for link, length in LENGTHS.items():
                row = {"recording": recording, "link_id": link, "link_length_m": length,
                       "interval_start_s": index * 5.0, "interval_end_s": index * 5.0 + 5.0,
                       "observed_link_vehicles": 4.0, "observed_boundary_count": 2.0}
                shared = rng.normal()
                for model, scale in zip(MODELS, (0.3, 1.0, 1.0, 1.0, 0.35)):
                    noise = shared if model in identical else rng.normal()
                    row[f"{model}_link_vehicles"] = 4.0 + scale * noise
                    row[f"{model}_boundary_count"] = 2.0 + scale * rng.normal()
                for prefix in ["observed"] + list(MODELS):
                    row[f"{prefix}_density_veh_km"] = row[f"{prefix}_link_vehicles"] / length * 1000
                    row[f"{prefix}_flow_veh_h"] = row[f"{prefix}_boundary_count"] * 720
                rows.append(row)
    return pd.DataFrame(rows)


def test_build_writes_every_table(tmp_path):
    frame = _frame()
    path = tmp_path / "matched_evaluation.csv"
    frame.to_csv(path, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ps.build(path, tmp_path / "out", reps=99)
    for name in ("effect_sizes", "bandwidth_sensitivity", "bandwidth_summary", "correlation_diagnostics",
                 "error_correlation", "bootstrap", "holm"):
        assert (tmp_path / "out" / f"{name}.csv").exists()


def test_vehicle_effect_sizes_match_unit_conversion():
    frame = _frame()
    tests = compute(frame)
    effects = ps.effect_sizes(frame, tests, ps.holm_table(tests))
    flow = effects[(effects.metric == "flow_veh_h") & (effects.model_a == "ctm") & (effects.model_b == "pw")].iloc[0]
    assert flow.vehicle_mae_difference_a_minus_b * 720 == pytest.approx(flow.mae_difference_a_minus_b)
    assert set(zip(effects.model_a, effects.model_b)) == set(ps.PAIRS)


def test_reported_bandwidth_never_changes_its_own_conclusions():
    long = ps.bandwidth_sensitivity(_frame(), bandwidths=(0, 3, 8))
    reported = long[long.bandwidth == "reported"]
    assert set(reported.bandwidth_lags) == {3}
    assert not reported.conclusion_changed.any()
    same = long[long.bandwidth == 3].set_index(["scope", "metric", "model_a", "model_b"]).two_sided_normal_p
    assert same.to_numpy() == pytest.approx(
        reported.set_index(["scope", "metric", "model_a", "model_b"]).loc[same.index].two_sided_normal_p.to_numpy())


def test_identical_predictions_give_no_correlation_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        diagnostics = ps.correlation_diagnostics(_frame())
    same = diagnostics[(diagnostics.model_a == "pq") & (diagnostics.model_b == "ltm") &
                       (diagnostics.metric == "density_veh_km")]
    assert (same.links_with_identical_predictions == 4).all()


def test_bootstrap_is_reproducible_and_agrees_on_clear_effects():
    frame = _frame()
    tests = compute(frame)
    first = ps.block_bootstrap(frame, tests, block_lengths=(4,), reps=199)
    second = ps.block_bootstrap(frame, tests, block_lengths=(4,), reps=199)
    pd.testing.assert_frame_equal(first, second)
    clear = first[(first.model_a == "ctm") & (first.model_b == "pq") & (first.statistic == "mae_difference")]
    assert clear.bootstrap_excludes_zero.all() and clear.agrees_with_hac_test.all()


def test_block_indices_cover_each_recording_length():
    index = ps._block_indices(np.random.default_rng(0), 23, 5, 7)
    assert index.shape == (7, 23)
    assert index.min() >= 0 and index.max() <= 22
