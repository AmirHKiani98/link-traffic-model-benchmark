"""The evaluation modules' geometry hash and the calibration tie-break."""
import polars as pl
import pytest
from shapely.geometry import Point

from src.evaluation.export_matched import GEO_HASH
from src.evaluation.grid_calibration import CELL_LENGTH_M, select
from src.preprocessing.geo_loader import GeoLoader


def test_geo_hash_is_the_corridor_geometry(tmp_path):
    nodes = pl.read_csv("traffic_lights.csv").select("lat", "lon").to_numpy().tolist()
    geo = GeoLoader(locations=[Point(lon, lat) for lat, lon in nodes], cache=str(tmp_path),
                    cell_length=CELL_LENGTH_M, testing=True)
    assert geo.get_hash_str() == GEO_HASH


def _row(w, kj, score):
    return {"model": "sq", "uf": 50.0, "w": w, "kj": kj, "q": 3000.0, "density_mae_veh_km": score, "error": ""}


def test_ties_select_the_largest_value_of_every_parameter():
    rows = [_row(10.0, 600.0, 1.0), _row(10.0, 750.0, 1.0), _row(10.0, 150.0, 2.0)]
    best, tied = select(rows, "density_mae_veh_km")
    assert (best["kj"], len(tied)) == (750.0, 2)


def test_ties_without_an_axiswise_largest_point_are_reported():
    # The lexicographic maximum (w 40, kj 600) is not the largest jam density.
    rows = [{**_row(40.0, 600.0, 1.0), "model": "ltm"}, {**_row(30.0, 750.0, 1.0), "model": "ltm"}]
    with pytest.raises(ValueError, match="largest value of every parameter"):
        select(rows, "density_mae_veh_km")
