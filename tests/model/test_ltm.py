"""The current LTM returns local density and flow derivatives."""

from src.common_utility.units import Units
from src.model.ltm import LTM
import pytest


def test_ltm_local_derivatives_have_consistent_units():
    result = LTM.run({
        "link_id": 1,
        "cell_id": 1,
        "x": 1 * Units.M,
        "dt": 5 * Units.S,
        "trajectory_time": 0.0,
        "N_t_x_over_uf_0": 10,
        "N_t_linklength_minus_x_over_wave_L": 20,
        "N_teps_x_over_uf_0": 12,
        "N_tpes_linklength_minus_x_over_wave_L": 20,
        "N_t_xeps_over_uf_0": 9,
        "N_t_linklength_minus_xeps_over_wave_L": 20,
        "next_occupancy": 1,
        "jam_density_link": 180 * Units.PER_KM,
        "link_length": 100 * Units.M,
        "cell_length": 1 * Units.M,
        "eps_x": 1 * Units.M,
        "eps_t": 1 * Units.S,
        "next_exit": 0,
        "actual_outflow": 2 * Units.PER_SEC,
        "tl_status": None,
    })
    assert result["q"] == 7200
    assert result["k"] == 1000
    assert result["next_k"] == 1000
    assert result["next_q"] == 7200


@pytest.mark.parametrize(("status", "expected_outflow", "expected_occupancy"),
                         [(0, 0, 6), (1, 2880, 2), (None, 2880, 2)])
def test_ltm_link_sending_receiving_and_signal(status, expected_outflow, expected_occupancy):
    task = {
        "task_type": "link", "link_id": 1, "trajectory_time": 0.0,
        "dt": 5 * Units.S, "link_length": 100 * Units.M,
        "jam_density_link": 100 * Units.PER_KM,
        "q_max": 3600 * Units.PER_HR,
        "N_up_free": 8, "N_down_wave": 1,
        "N_up_current": 5, "N_down_current": 4,
        "current_number_of_vehicles": 4, "next_occupancy": 3,
        "inflow": {1: 0.4 * Units.PER_SEC},
        "actual_outflow": {1: 0.2 * Units.PER_SEC},
        "is_tl": True, "tl_status": status,
    }
    result = LTM.run(task)
    assert result["sending_count"] == (0 if status == 0 else 4)
    assert result["receiving_count"] == 5
    assert result["new_outflow"] == expected_outflow
    assert result["new_occupancy"] == expected_occupancy
    assert result["new_occupancy"] == pytest.approx(
        4 + result["new_inflow"] * 5 / 3600 - result["new_outflow"] * 5 / 3600)
