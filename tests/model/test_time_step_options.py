"""Numerical options used by the time-step sensitivity checks."""

import math

import pytest

from src.common_utility.units import Units
from src.model.ctm import CTM
from src.model.pw import PW


def _ctm(**extra):
    kwargs = {"cell_occupancies": [3.0, 2.0, 0.0, 1.0], "cell_capacities": [12.0, 12.0, 12.0, 2.0],
              "cell_lengths": [20.8, 20.8, 20.8, 3.7], "inflow": {"1.0": 1800 * Units.PER_HR},
              "free_flow_speed": 50 * Units.KM_PER_HR, "wave_speed": 20 * Units.KM_PER_HR,
              "q_max": 4500 * Units.PER_HR, "dt": 5 * Units.S, "is_tl": True, "tl_status": 1}
    kwargs.update(extra)
    return CTM.predict(kwargs)


def test_ctm_default_substeps_satisfy_cfl_on_the_shortest_cell():
    _, _, substeps = _ctm()
    speed = (50 * Units.KM_PER_HR).to(Units.M_PER_SEC).value
    assert substeps == math.ceil(5 * speed / 3.7)
    assert speed * 5 / substeps <= 3.7


def test_ctm_courant_limit_and_override_change_only_the_step_count():
    _, _, base = _ctm()
    _, _, half = _ctm(courant_limit=0.5)
    _, _, single = _ctm(substeps=1)
    assert half >= 2 * base - 1 and single == 1
    occupancy, outflow, _ = _ctm(courant_limit=1.0)
    assert (occupancy, outflow) == tuple(_ctm()[:2])
    with pytest.raises(ValueError):
        _ctm(courant_limit=1.5)


def test_pw_substeps_conserve_vehicles_and_respect_cfl():
    vehicles, speeds, lengths = [2.0, 1.0, 0.5], [12.0, 10.0, 14.0], [20.8, 20.8, 3.7]
    substeps = PW.cfl_substeps(speeds, lengths, 5.0)
    assert substeps == math.ceil(14.0 * 5 / 3.7)
    after, departed = PW.density_substeps(vehicles, speeds, lengths, 0.4, 5.0, False, substeps)
    assert sum(after) + departed[-1] == pytest.approx(sum(vehicles) + 0.4 * 5)
    assert min(after) >= 0
    red_after, red_departed = PW.density_substeps(vehicles, speeds, lengths, 0.0, 5.0, True, substeps)
    assert red_departed[-1] == 0 and sum(red_after) == pytest.approx(sum(vehicles))


def test_pw_one_substep_equals_the_single_step_update():
    vehicles, speeds, lengths = [2.0, 1.0], [3.0, 4.0], [20.8, 20.8]
    after, departed = PW.density_substeps(vehicles, speeds, lengths, 0.2, 5.0, False, 1)
    first_out = min(2.0 / 20.8 * 3.0 * 5, 2.0 + 1.0)
    assert after[0] == pytest.approx(2.0 + 1.0 - first_out)
    assert departed[-1] == pytest.approx(min(1.0 / 20.8 * 4.0 * 5, 1.0 + first_out))
