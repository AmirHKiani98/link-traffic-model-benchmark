"""Signal behavior at the CTM downstream boundary."""

import pytest

from src.common_utility.units import Units
from src.model.ctm import CTM


@pytest.mark.parametrize(
    ("status", "is_tl", "cell_length", "expected_outflow", "expected_occupancy", "substeps"),
    [
        (0, True, 10, 0, 2, 1),
        (1, True, 10, 3600, 1, 1),
        (None, True, 10, 3600, 1, 1),
        (0, False, 10, 3600, 1, 1),
        (1, True, 5, 3600, 1, 2),
    ],
)
def test_ctm_signal_convention(status, is_tl, cell_length, expected_outflow, expected_occupancy, substeps):
    result = CTM.run({
        "occupancy_list": [2],
        "inflow": {"1.0": 0 * Units.PER_HR},
        "actual_outflow": {},
        "next_occupancy": [0],
        "trajectory_time": 0,
        "link_id": 1,
        "is_tl": is_tl,
        "tl_status": status,
        "cell_capacities": [10],
        "cell_lengths": [cell_length],
        "flow_capacity": 2,
        "q_max": 3600 * Units.PER_HR,
        "free_flow_speed": 10 * Units.M_PER_SEC,
        "wave_speed": 5 * Units.M_PER_SEC,
        "alpha": 1,
        "dt": 1 * Units.S,
    })

    assert result["tl_status"] == status
    assert result["new_outflow"] == [expected_outflow]
    assert result["new_occupancy"] == [expected_occupancy]
    assert result["internal_substeps"] == substeps


def test_ctm_rejects_invalid_signal_status():
    with pytest.raises(ValueError, match="tl_status"):
        CTM.run({
            "occupancy_list": [1], "inflow": {}, "actual_outflow": {},
            "next_occupancy": [0], "trajectory_time": 0, "link_id": 1,
            "is_tl": True, "tl_status": 2, "cell_capacities": [10],
            "flow_capacity": 1, "q_max": 3600 * Units.PER_HR,
            "alpha": 1, "dt": 1 * Units.S,
        })


def test_ctm_unequal_cells_conserve_vehicles_with_substeps():
    occupancy, outflow, substeps = CTM.predict({
        "cell_occupancies": [5, 0],
        "cell_capacities": [10, 5],
        "cell_lengths": [10, 5],
        "inflow": {1: 3600 * Units.PER_HR},
        "free_flow_speed": 10 * Units.M_PER_SEC,
        "wave_speed": 5 * Units.M_PER_SEC,
        "q_max": 3600 * Units.PER_HR,
        "dt": 1 * Units.S,
        "is_tl": True,
        "tl_status": 1,
    })
    assert substeps == 2
    assert sum(occupancy) == pytest.approx(5 + 1 - outflow[-1] / 3600)
    assert min(occupancy) >= 0
