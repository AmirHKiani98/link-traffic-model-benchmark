"""Tests for the Spatial Queue model."""
import logging
from rich.logging import RichHandler
from src.model.spatial_queue import SpatialQueue
from src.common_utility.units import Units

logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("rich")


def test_next_occupancy_is_evaluation_only():
    args = {
        "q_max_up": 10 * Units.PER_HR,
        "q_max_down": 5 * Units.PER_HR,
        "next_occupancy": 7,
        "cummulative_count_upstream_offset": 12,
        "cummulative_count_upstream": 15,
        "cummulative_count_downstream": 10,
        "link_length": 1 * Units.KM,
        "k_j": 20 * Units.PER_KM,
        "dt": 1 * Units.HR,
        "trajectory_time": 0,
        "link_id": 1,
        "tl_status": 1,
        "entry_count": 3,
        "current_number_of_vehicles": 5,
        "inflow": {1: 3 * Units.PER_HR},
        "actual_outflow": {},
    }

    first = SpatialQueue.run(args)
    second = SpatialQueue.run({**args, "next_occupancy": 100})

    assert first["new_inflow"] == 3
    assert first["new_outflow"] == 2
    assert first["new_occupancy"] == 6
    assert second["new_occupancy"] == first["new_occupancy"]
    assert first["next_occupancy"] == 7
    assert second["next_occupancy"] == 100


def test_spatial_queue():
    """
    Test the Spatial Queue flow constraints.
    Based on the table 9.1 - Stephen Boyles
    """
    dt = 1 * Units.HR
    q_max_up = 10 * Units.PER_HR
    q_max_down = 5 * Units.PER_HR
    L = 1 * Units.KM
    k_j = 20/L
    uf = L/(3*dt)
    table = {
        "cummulative_count_upstream": [0, 1, 5, 10, 17, 21, 25, 30, 30, 30, 30],
        "cummulative_count_downstream": [0, 0, 0, 0, 1, 5, 10, 15, 20, 25, 30],
    }

    expected_values = {
        "sending_flow": [0, 0, 0, 1, 4, 5, 5, 5, 5, 5, 0],
        "receiving_flow": [10, 10, 10, 10, 4, 4, 5, 5, 10, 10, 10],
    }
    for t in [i * Units.HR for i in range(len(expected_values["sending_flow"]))]:
        t_before = int((t + dt - L/uf).to(Units.HR).value)
        t_current = int(t.to(Units.HR).value)
        if t_before < 0:
            cummulative_count_upstream_offset = 0
            cummulative_count_downstream = 0
            cummulative_count_upstream = 0
        else:
            cummulative_count_upstream_offset = table["cummulative_count_upstream"][t_before]
            cummulative_count_downstream = table["cummulative_count_downstream"][t_current]
            cummulative_count_upstream = table["cummulative_count_upstream"][t_current]

        values = SpatialQueue.run({
            "cummulative_count_upstream_offset": cummulative_count_upstream_offset,
            "cummulative_count_upstream": cummulative_count_upstream,
            "cummulative_count_downstream": cummulative_count_downstream,
            "link_length": L,
            "k_j": k_j,
            "dt": dt,
            "q_max_up": q_max_up,
            "q_max_down": q_max_down,
            "next_occupancy": 0,
            "link_id": 1,
            "trajectory_time": 0,
            "tl_status": 1,
            "entry_count": 0,
            "current_number_of_vehicles": max(0, cummulative_count_upstream - cummulative_count_downstream),
            "inflow": {},
            "actual_outflow": {},
        })
        i = int(t.to(Units.HR).value)

        assert values["new_outflow"] == expected_values["sending_flow"][i]
        assert values["receiving_flow"] == expected_values["receiving_flow"][i]
