import polars as pl

from src.preprocessing.data_loader import DataLoader


def test_missing_cell_speeds_never_use_later_observations():
    frames = pl.DataFrame({"speed": [None, None, 40.0, None, 25.0]})

    filled = DataLoader._fill_missing_speeds(frames)

    assert filled["speed"].to_list() == [0.0, 0.0, 40.0, 40.0, 25.0]
