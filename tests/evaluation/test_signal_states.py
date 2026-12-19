"""Stop-line state summary at interval starts and its departure check."""

import math

import pandas as pd
import pytest

from src.evaluation.signal_states import link_states


def test_link_states_counts_starts_changes_and_departures():
    # 0.2-s intervals (5 ticks) and a 0.08-s look-ahead (2 ticks) keep the example small.
    status = pd.Series([0, 0, 0, 1, 1, 1, 1, 1, math.nan, 1, 1, 1], index=range(12), dtype=float)
    departures = pd.Series([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0], index=range(12))
    result = link_states(status, departures, starts=[0, 5, 8], step_s=0.2, window_s=0.08)

    assert (result["red_at_start"], result["green_at_start"], result["unknown_at_start"]) == (1, 1, 1)
    assert result["red_start_turns_green_within_interval"] == 1
    assert result["green_start_turns_red_within_interval"] == 0
    # The window after frame tau is [tau, tau + 2 ticks). The departure during
    # tick 2 follows red frames 1 and 2; the one during tick 6 follows green
    # frames 5 and 6. Frame 0 (red) and the other green frames see none.
    assert result["red_frames"] == 3 and result["green_frames"] == 8
    assert result["p_departure_within_2s_red_frame"] == pytest.approx(2 / 3)
    assert result["p_departure_within_2s_green_frame"] == pytest.approx(2 / 8)
