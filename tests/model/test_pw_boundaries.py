"""PW boundary updates preserve the first cell and signal discharge."""

import pytest

from src.common_utility.units import Units
from src.model.pw import PW


@pytest.mark.parametrize(("status", "expected_exit"), [(0, 0), (1, 360), (None, 360)])
def test_pw_two_cell_conservation(status, expected_exit):
    result = PW.run({
        "link_id": 1,
        "densities": [0.01 * Units.PER_M, 0.02 * Units.PER_M],
        "speeds": [36 * Units.KM_PER_HR, 18 * Units.KM_PER_HR],
        "cell_lengths": [100 * Units.M, 100 * Units.M],
        "dt": 1 * Units.S,
        "free_flow_speed": 36 * Units.KM_PER_HR,
        "jam_density_link": 180 * Units.PER_KM,
        "tl_status": status,
        "next_occupancy": [0, 0],
        "trajectory_time": 0,
        "inflow": {1: 360 * Units.PER_HR},
        "actual_outflow": {},
    })
    assert result["outflow"][-1] == expected_exit
    assert sum(density * 100 for density in result["new_densities"]) == pytest.approx(
        3 + 0.1 - expected_exit / 3600
    )


def test_pw_one_cell_red_boundary():
    result = PW.run({
        "link_id": 1,
        "densities": [0.01 * Units.PER_M],
        "speeds": [36 * Units.KM_PER_HR],
        "cell_lengths": [100 * Units.M],
        "dt": 1 * Units.S,
        "free_flow_speed": 36 * Units.KM_PER_HR,
        "jam_density_link": 180 * Units.PER_KM,
        "tl_status": 0,
        "next_occupancy": [0],
        "trajectory_time": 0,
        "inflow": {},
        "actual_outflow": {},
    })
    assert result["outflow"] == [0]
    assert result["new_densities"] == pytest.approx([0.01])


def _short_cell(**extra):
    return PW.run({
        "link_id": 1,
        "densities": [0.1 * Units.PER_M],
        "speeds": [100 * Units.KM_PER_HR],
        "cell_lengths": [10 * Units.M],
        "dt": 5 * Units.S,
        "free_flow_speed": 100 * Units.KM_PER_HR,
        "jam_density_link": 180 * Units.PER_KM,
        "tl_status": 1,
        "next_occupancy": [0],
        "trajectory_time": 0,
        "inflow": {},
        "actual_outflow": {},
        **extra,
    })


def test_pw_short_cell_limits_outflow_to_available_vehicle():
    # A single explicit step (Courant number 13.9): the limiter
    # empties the cell in one step.
    result = _short_cell(substeps=1)
    assert result["new_densities"] == [0]
    assert result["outflow"] == pytest.approx([720])


def test_pw_default_substeps_conserve_the_vehicle_in_a_short_cell():
    # Default: 14 CFL-compliant substeps; the vehicle leaves gradually and
    # the cell never holds a negative count.
    result = _short_cell()
    remaining = result["new_densities"][0] * 10
    departed = result["outflow"][0] * 5 / 3600
    assert remaining >= 0 and remaining + departed == pytest.approx(1.0)
    assert departed > 0.99
