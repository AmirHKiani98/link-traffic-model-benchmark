"""The queue-model comparator uses the last physical cell boundary."""

from src.visualization.plotter import downstream_outflow


def test_downstream_cell_is_sorted_numerically():
    assert downstream_outflow({"1.0": 800, "10.0": 250, "2.0": 600}) == 250
