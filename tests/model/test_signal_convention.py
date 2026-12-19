"""Queue models use the same red, green, and unknown convention."""

import pytest

from src.common_utility.signal import is_red
from src.common_utility.units import Units
from src.model.point_queue import PointQueue
from src.model.spatial_queue import SpatialQueue


@pytest.mark.parametrize("model", [PointQueue, SpatialQueue])
@pytest.mark.parametrize(("status", "expected_outflow"), [(0, 0), (1, 2), (None, 2)])
def test_queue_signal_status(model, status, expected_outflow):
    result = model.run({
        "q_max_up": 10 * Units.PER_HR,
        "q_max_down": 5 * Units.PER_HR,
        "next_occupancy": 0,
        "cummulative_count_upstream_offset": 12,
        "cummulative_count_upstream": 15,
        "cummulative_count_downstream": 10,
        "dt": 1 * Units.HR,
        "tl_status": status,
        "entry_count": 0,
        "trajectory_time": 0,
        "link_id": 1,
        "current_number_of_vehicles": 5,
        "inflow": {},
        "actual_outflow": {},
        "link_length": 1 * Units.KM,
        "k_j": 20 * Units.PER_KM,
    })
    assert result["new_outflow"] == expected_outflow
    assert result["tl_status"] == status


def test_invalid_signal_status_is_rejected():
    with pytest.raises(ValueError, match="Invalid signal status"):
        is_red(2)
