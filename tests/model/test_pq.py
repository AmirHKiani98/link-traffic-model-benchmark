"""
This is a test module for the Point Queue model.
"""
import logging
from rich.logging import RichHandler
from src.model.point_queue import PointQueue
from src.common_utility.units import Units

logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("rich")

def test_point_queue():
    """
    Test the Point Queue model.
    Based on the table 9.1 - Stephen Boyles
    """
    dt = 1 * Units.HR
    q_max_up = 10 * Units.PER_HR
    q_max_down = 5 * Units.PER_HR
    L = 1 * Units.KM
    uf = L/(3*dt)
    table = {
        "cummulative_count_upstream": [0, 1, 5, 10, 17, 27, 30, 30, 30, 30, 30],
        "cummulative_count_downstream": [0, 0, 0, 0, 1, 5, 10, 15, 20, 25, 30],
    }

    expected_values = {
        "sending_flow": [0, 0, 0, 1, 4, 5, 5, 5, 5, 5, 0],
        "receiving_flow": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
    }
    cummulative_count_downstreams = []
    cummulative_count_upstream_offsets = []
    for t in [i * Units.HR for i in range(len(table["cummulative_count_upstream"]))]:
        t_before = int((t + dt - L/uf).to(Units.HR).value)
        t_current = int(t.to(Units.HR).value)
        logger.debug(f"t_before: {t_before}, t_current: {t_current}")
        if t_before < 0:
            cummulative_count_upstream_offset = 0
        else:
            cummulative_count_upstream_offset = table["cummulative_count_upstream"][t_before]
        cummulative_count_downstream = table["cummulative_count_downstream"][t_current]

        cummulative_count_downstreams.append(cummulative_count_downstream)
        cummulative_count_upstream_offsets.append(cummulative_count_upstream_offset)
        values = PointQueue.run({
            "cummulative_count_upstream_offset": cummulative_count_upstream_offset,
            "cummulative_count_upstream": table["cummulative_count_upstream"][t_current],
            "cummulative_count_downstream": cummulative_count_downstream,
            "dt": dt,
            "q_max_up": q_max_up,
            "q_max_down": q_max_down,
            "next_occupancy": 0,
            "trajectory_time": t,
            "link_id": 1,
            "tl_status": 1,
            "entry_count": 0,
            "current_number_of_vehicles": max(0, table["cummulative_count_upstream"][t_current] - cummulative_count_downstream),
            "inflow": {},
            "actual_outflow": {},
        })
        i = int(t.to(Units.HR).value)
       
        assert values["new_outflow"] == expected_values["sending_flow"][i]
        assert values["receiving_flow"] == expected_values["receiving_flow"][i]
    logger.debug(
        f"cummulative_count_downstreams: {cummulative_count_downstreams},\n"
        f"cummulative_count_upstream_offsets: {cummulative_count_upstream_offsets}"
    )
    # Cumulative Count Upstream: [0, 0, 0, 1, 5, 10, 17, 27, 30, 30, 30]
    # Cumulative Count Downstream: [0, 0, 0, 0, 1, 5, 10, 15, 20, 25, 30]


def test_point_queue_uses_interval_boundary_inflow():
    result = PointQueue.run({
        "q_max_up": 3600 * Units.PER_HR,
        "q_max_down": 3600 * Units.PER_HR,
        "next_occupancy": 0,
        "cummulative_count_upstream_offset": 0,
        "cummulative_count_upstream": 0,
        "cummulative_count_downstream": 0,
        "dt": 5 * Units.S,
        "tl_status": 1,
        "entry_count": 1,
        "trajectory_time": 0,
        "link_id": 1,
        "current_number_of_vehicles": 0,
        "inflow": {1: 1 * Units.PER_SEC},
        "actual_outflow": {},
    })
    assert result["new_occupancy"] == 5
    assert result["new_inflow"] == 3600


def test_point_queue_cannot_send_more_vehicles_than_available():
    result = PointQueue.run({
        "q_max_up": 3600 * Units.PER_HR,
        "q_max_down": 3600 * Units.PER_HR,
        "next_occupancy": 0,
        "cummulative_count_upstream_offset": 10,
        "cummulative_count_upstream": 10,
        "cummulative_count_downstream": 0,
        "dt": 5 * Units.S,
        "tl_status": None,
        "entry_count": 0,
        "trajectory_time": 0,
        "link_id": 1,
        "current_number_of_vehicles": 0,
        "inflow": {},
        "actual_outflow": {},
    })
    assert result["new_outflow"] == 0
    assert result["new_occupancy"] == 0
