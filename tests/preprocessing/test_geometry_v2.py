"""Geometry version 2: true lengths, equal cells, and the corridor ends."""
import numpy as np
from pyproj import Geod
from shapely.geometry import Point as POINT

from src.common_utility.units import Units
from src.preprocessing.geo_loader import GeoLoader
from src.preprocessing.spatial_line import SpatialLine, metric_crs

# Corridor nodes of traffic_lights.csv (lat, lon).
NODES = [(37.9803, 23.7354), (37.9796, 23.7360), (37.9790, 23.736460),
         (37.9781, 23.7371), (37.9775, 23.7377), (37.9762, 23.7377)]
CELL_M = 20.833333333333336
GEOD = Geod(ellps="WGS84")


def _loader(tmp_path, **kwargs):
    return GeoLoader(locations=[POINT(lon, lat) for lat, lon in NODES], cache=str(tmp_path),
                     cell_length=CELL_M, testing=True, **kwargs)


def _metres(quantity):
    return quantity.to(Units.M).value


def test_metric_crs_is_the_utm_zone():
    assert metric_crs(23.7354, 37.9803) == "EPSG:32634"
    assert metric_crs(-0.1, 51.5) == "EPSG:32630"
    assert metric_crs(151.2, -33.9) == "EPSG:32756"


def test_lengths_match_geodesic_distances():
    # Web Mercator overstated these lengths by about 27%.
    for (lat1, lon1), (lat2, lon2) in zip(NODES, NODES[1:]):
        _, _, geodesic = GEOD.inv(lon1, lat1, lon2, lat2)
        length = _metres(SpatialLine(POINT(lon1, lat1), POINT(lon2, lat2)).get_length())
        assert abs(length / geodesic - 1) < 1e-3


def test_equal_cells_are_not_shorter_than_the_nominal_length(tmp_path):
    geo = _loader(tmp_path)
    for link in geo.links.values():
        lengths = [_metres(cell.get_length()) for cell in link.cells.values()]
        link_length = _metres(link.get_length())
        assert len(lengths) == max(1, int(np.floor(link_length / CELL_M)))
        assert abs(sum(lengths) - link_length) < 1e-6
        assert max(lengths) - min(lengths) < 1e-6
        assert min(lengths) >= CELL_M - 1e-9


def test_remainder_cells_remain_available(tmp_path):
    geo = _loader(tmp_path, equal_cells=False)
    lengths = [_metres(cell.get_length()) for cell in geo.links[4].cells.values()]
    assert all(abs(length - CELL_M) < 1e-6 for length in lengths[:-1])
    assert lengths[-1] < CELL_M


def test_hash_changes_with_the_geometry_version(tmp_path):
    assert _loader(tmp_path).get_hash_str() != "aec40973"
    assert _loader(tmp_path).get_hash_str() != _loader(tmp_path, equal_cells=False).get_hash_str()


def test_points_beyond_the_corridor_ends_are_flagged(tmp_path):
    geo = _loader(tmp_path)
    (lat1, lon1), (lat2, lon2) = NODES[0], NODES[1]
    azimuth, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    before_lon, before_lat, _ = GEOD.fwd(lon1, lat1, azimuth + 180, 10.0)   # 10 m upstream of I1
    after_lon, after_lat, _ = GEOD.fwd(lon1, lat1, azimuth, 10.0)           # 10 m into link 1
    (lat5, lon5), (lat6, lon6) = NODES[4], NODES[5]
    azimuth5, _, _ = GEOD.inv(lon5, lat5, lon6, lat6)
    past_lon, past_lat, _ = GEOD.fwd(lon6, lat6, azimuth5, 5.0)            # 5 m past the last node
    inside_lon, inside_lat, _ = GEOD.fwd(lon6, lat6, azimuth5 + 180, 5.0)  # 5 m before it
    # A point beyond the start of an interior link is not a corridor end.
    mid_lon, mid_lat = NODES[2][1], NODES[2][0]
    mask = geo.outside_corridor_ends(
        [1, 1, 5, 5, 3],
        [before_lon, after_lon, past_lon, inside_lon, mid_lon],
        [before_lat, after_lat, past_lat, inside_lat, mid_lat])
    assert mask.tolist() == [True, False, True, False, False]


def test_positions_along_are_signed_metres():
    (lat1, lon1), (lat2, lon2) = NODES[0], NODES[1]
    line = SpatialLine(POINT(lon1, lat1), POINT(lon2, lat2))
    azimuth, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    lons, lats = [], []
    for distance in (-10.0, 0.0, 30.0):
        lon, lat, _ = GEOD.fwd(lon1, lat1, azimuth if distance >= 0 else azimuth + 180, abs(distance))
        lons.append(lon); lats.append(lat)
    assert np.allclose(line.positions_along(lons, lats), [-10.0, 0.0, 30.0], atol=0.05)


def test_corridor_file_drops_vehicles_waiting_before_the_first_node(tmp_path):
    from types import SimpleNamespace
    import polars as pl
    from src.preprocessing.data_loader import DataLoader

    geo = _loader(tmp_path)
    (lat1, lon1), (lat2, lon2) = NODES[0], NODES[1]
    azimuth, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    points = [GEOD.fwd(lon1, lat1, azimuth + 180, 12.0), GEOD.fwd(lon1, lat1, azimuth, 12.0)]
    linked = tmp_path / "linked.csv"
    pl.DataFrame({"track_id": [1, 2], "lon": [p[0] for p in points], "lat": [p[1] for p in points],
                  "speed": [0.0, 20.0], "trajectory_time": [0.0, 0.0], "link_id": [1, 1], "cell_id": [1, 1],
                  "distance_from_link": [12.0, 0.0]}).write_csv(linked)
    loader = DataLoader.__new__(DataLoader)
    loader.params = SimpleNamespace(cache_dir=str(tmp_path))
    loader.geo_loader = geo
    loader.line_threshold = 20
    kept = pl.read_csv(loader._get_vehicle_on_corridor_df(str(linked), "d1", "20181029", "0800_0830"))
    # The vehicle 12 m before I1 is within 20 m of link 1's end point, but not on link 1.
    assert kept["track_id"].to_list() == [2]
