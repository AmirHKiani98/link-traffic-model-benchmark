"""Paired tests keep links paired at each interval and pool separate recordings."""

import math

import pandas as pd
import pytest

from src.evaluation.manuscript_stats import MODELS, analyze, hac_mean, newey_west_lags
from src.evaluation.manuscript_stats import Z_95


def test_hac_constant_effect_has_zero_uncertainty():
    assert hac_mean([3.0] * 8, bandwidth=2) == (3.0, 0.0)


def test_newey_west_rule_for_manuscript_sample_sizes():
    assert newey_west_lags(145) == 4
    assert newey_west_lags(181) == 4


def _matched(recording, ctm_error, n_times, step=5.0, links=(1, 2, 3, 4)):
    rows = []
    for index in range(n_times):
        for link in links:
            row = {"recording": recording, "link_id": link,
                   "interval_start_s": index * step, "interval_end_s": index * step + step,
                   "observed_density_veh_km": 0.0, "observed_flow_veh_h": 0.0}
            for model in MODELS:
                row[f"{model}_density_veh_km"] = ctm_error if model == "ctm" else 0.0
                row[f"{model}_flow_veh_h"] = ctm_error if model == "ctm" else 0.0
            rows.append(row)
    return rows


def test_pooled_effect_uses_equal_and_row_weights(tmp_path):
    path = tmp_path / "matched_evaluation.csv"
    pd.DataFrame(_matched("first", 1.0, 6) + _matched("second", 2.0, 10)).to_csv(path, index=False)
    output = tmp_path / "stats.csv"
    # 10 pairs x 5 scopes x 2 metrics x (2 recordings + 2 pooled weightings)
    assert analyze(path, output, bandwidth=1) == 400
    result = pd.read_csv(output)
    select = lambda recording: result[(result.recording == recording) & (result.scope == "ALL") &
                                      (result.metric == "density_veh_km") & (result.model_a == "ctm") &
                                      (result.model_b == "pw")].iloc[0]
    equal, row_weighted = select("POOLED_EQUAL_RECORDING"), select("POOLED_ROW_WEIGHTED")
    assert equal.n_interval_starts == 16
    assert equal.n_matched_link_intervals == 64
    assert equal.mse_difference_a_minus_b == pytest.approx((1 + 4) / 2)
    assert equal.rmse_a == pytest.approx(math.sqrt(2.5))
    assert row_weighted.mse_difference_a_minus_b == pytest.approx((6 + 10 * 4) / 16)
    assert equal.standard_error == 0
    assert equal.favours == "pw"


def test_rejects_gaps_between_interval_starts(tmp_path):
    rows = [row for row in _matched("first", 1.0, 8) if row["interval_start_s"] != 15.0]
    path = tmp_path / "matched_evaluation.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="consecutive"):
        analyze(path, tmp_path / "stats.csv", bandwidth=1)


def test_rejects_missing_link_at_an_interval(tmp_path):
    rows = _matched("first", 1.0, 8)[:-1]
    path = tmp_path / "matched_evaluation.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="every link"):
        analyze(path, tmp_path / "stats.csv", bandwidth=1)


def _random_matched(seed=0, recordings=(("first", 40), ("second", 55)), links=(1, 2, 3, 4)):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for recording, n_times in recordings:
        for index in range(n_times):
            for link in links:
                row = {"recording": recording, "link_id": link, "interval_start_s": index * 5.0,
                       "interval_end_s": index * 5.0 + 5.0, "observed_density_veh_km": 30.0,
                       "observed_flow_veh_h": 1000.0}
                for scale, model in zip((1.0, 2.0, 2.0, 2.2, 1.1), MODELS):
                    row[f"{model}_density_veh_km"] = 30.0 + scale * rng.normal()
                    row[f"{model}_flow_veh_h"] = 1000.0 + 100 * scale * rng.normal()
                rows.append(row)
    return pd.DataFrame(rows)


def test_effect_sizes_for_a_constant_error(tmp_path):
    path = tmp_path / "matched_evaluation.csv"
    pd.DataFrame(_matched("first", 1.0, 6) + _matched("second", 2.0, 10)).to_csv(path, index=False)
    analyze(path, tmp_path / "stats.csv", bandwidth=1)
    result = pd.read_csv(tmp_path / "stats.csv")
    row = result[(result.recording == "POOLED_EQUAL_RECORDING") & (result.scope == "ALL") &
                 (result.metric == "flow_veh_h") & (result.model_a == "ctm") & (result.model_b == "pq")].iloc[0]
    assert row.mae_a == pytest.approx(1.5)
    assert row.mae_b == 0
    assert row.mae_difference_a_minus_b == pytest.approx(1.5)
    assert row.mae_difference_se == 0 and row.mae_difference_p == 0
    assert row.rmse_difference_ci95_low == pytest.approx(row.rmse_difference_ci95_high)
    assert row.bandwidth_lags == 1


def test_rmse_interval_is_the_mse_interval_in_rmse_units(tmp_path):
    path = tmp_path / "matched_evaluation.csv"
    _random_matched().to_csv(path, index=False)
    analyze(path, tmp_path / "stats.csv")
    result = pd.read_csv(tmp_path / "stats.csv")
    total = result.rmse_a + result.rmse_b
    assert (result.rmse_difference_ci95_low * total).to_numpy() == pytest.approx(
        (result.rmse_difference_a_minus_b * total - Z_95 * result.standard_error).to_numpy())
    excludes_zero = (result.rmse_difference_ci95_low > 0) | (result.rmse_difference_ci95_high < 0)
    assert (excludes_zero == (result.two_sided_normal_p < 0.05)).all()


def test_pooled_mae_difference_equals_difference_of_recording_maes(tmp_path):
    frame = _random_matched(seed=3)
    path = tmp_path / "matched_evaluation.csv"
    frame.to_csv(path, index=False)
    analyze(path, tmp_path / "stats.csv")
    result = pd.read_csv(tmp_path / "stats.csv")
    row = result[(result.recording == "POOLED_EQUAL_RECORDING") & (result.scope == "ALL") &
                 (result.metric == "density_veh_km") & (result.model_a == "ctm") & (result.model_b == "pw")].iloc[0]
    mae = lambda model: frame.assign(e=(frame[f"{model}_density_veh_km"] - frame.observed_density_veh_km).abs()
                                     ).groupby("recording").e.mean().mean()
    assert row.mae_difference_a_minus_b == pytest.approx(mae("ctm") - mae("pw"))
    assert row.n_interval_starts == 95


def test_holm_adjustment():
    from src.evaluation.manuscript_stats import holm
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]).tolist() == pytest.approx([1.0, 1.0])
