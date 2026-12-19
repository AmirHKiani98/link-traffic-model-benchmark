"""Within-link table: every model on the same observed cells."""

import pandas as pd
import pytest

from src.evaluation.manuscript_tables import within_link


def _cells(path, predicted):
    pd.DataFrame({
        "recording": "r", "link_id": 1, "interval_start_s": "0.00", "interval_end_s": "5.00",
        "boundary_id": "I2", "cell_id": [1, 2], "cell_length_m": [40.0, 60.0],
        "predicted_cell_vehicles": predicted, "predicted_boundary_count": ["", 0.0],
        "observed_cell_vehicles": [2.0, 1.0]}).to_csv(path, index=False)


def test_within_link_scores_every_model_on_the_same_cells(tmp_path):
    (tmp_path / "r").mkdir()
    _cells(tmp_path / "r" / "ctm.csv", [1.0, 2.0])
    _cells(tmp_path / "r" / "pw.csv", [2.0, 1.0])
    matched = tmp_path / "matched_evaluation.csv"
    pd.DataFrame([{"recording": "r", "link_id": 1, "interval_start_s": 0.0, "link_length_m": 100.0,
                   "observed_link_vehicles": 3.0, "ctm_link_vehicles": 3.0, "pq_link_vehicles": 4.0,
                   "sq_link_vehicles": 4.0, "ltm_link_vehicles": 4.0, "pw_link_vehicles": 3.0}]).to_csv(matched, index=False)

    table = within_link(tmp_path, matched)
    pooled = table[table.recording == "POOLED_EQUAL_RECORDING"].set_index(["model", "prediction"])
    own, uniform = "own cells", "link total spread uniformly"
    # CTM misplaces one vehicle in each direction: errors -25 and +16.7 veh/km.
    assert pooled.loc[("CTM", own), "length_weighted_mae_veh_km"] == pytest.approx(20.0)
    assert pooled.loc[("CTM", own), "per_cell_mae_veh_km"] == pytest.approx((25 + 50 / 3) / 2)
    assert pooled.loc[("PW", own), "length_weighted_mae_veh_km"] == pytest.approx(0.0)
    # PQ spreads 4 vehicles as 1.6 and 2.4: errors -10 and +23.3 veh/km.
    assert pooled.loc[("PQ", uniform), "length_weighted_mae_veh_km"] == pytest.approx(18.0)
    assert pooled.loc[("Observed", uniform), "length_weighted_mae_veh_km"] == pytest.approx(16.0)
    assert pooled.loc[("CTM", own), "n_cells"] == 2 and pooled.loc[("CTM", own), "n_link_intervals"] == 1
