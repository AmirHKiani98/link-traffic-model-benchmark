"""The exporter reads observations from preprocessing, not from model results."""

import csv
import json

import pytest

from src.evaluation.export_matched import export_recording, link_boundary_csv
from src.evaluation.matched import evaluate


RECORDING = "d1_20990101_0000_0030"
GEO = "g1"
HASH = "h1"
DT = 0.2  # five 0.04 s frames keeps the fixture small
TICKS = range(13)  # t = 0.00 ... 0.48 s


def _cell1(tick):
    return tick % 3


def _exit2(tick):
    return 1 if tick in (2, 7, 8) else 0


def _write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _fixture(tmp_path, echo_offset=0.0, link_offset=0):
    cache = tmp_path / "cache"
    cache.mkdir()
    # Link 1 runs from node 1 to node 2 in two cells (40 m + 60 m); coordinates are illustrative.
    _write_csv(cache / f"cells_{GEO}.csv",
               ["link_id", "cell_id", "cell_start_lon", "cell_start_lat", "cell_end_lon", "cell_end_lat", "cell_length_meters"],
               [[1, 1, 23.0, 37.0, 23.0, 37.00036, 40.0], [1, 2, 23.0, 37.00036, 23.0, 37.0009, 60.0]])
    nodes = tmp_path / "nodes.csv"
    _write_csv(nodes, ["lat", "lon"], [[37.0, 23.0], [37.0009, 23.0], [37.002, 23.0]])
    rows, links = [], []
    for tick in TICKS:
        time = round(tick * 0.04, 2)
        rows.append([time, 1, 1, 0, 0, _cell1(tick), 0.0])
        # The last cell's own exits are not link departures (a vehicle can
        # leave the link from cell 1); departures come from the boundary file.
        rows.append([time, 1, 2, 0, 0, 1, 0.0])
        links.append([time, 1, 0, _exit2(tick), _cell1(tick) + 1 + link_offset])
    _write_csv(cache / f"{RECORDING}_density_entry_exit_{GEO}.csv",
               ["trajectory_time", "link_id", "cell_id", "entry_count", "exit_count", "on_cell", "density"], rows)
    _write_csv(link_boundary_csv(cache, RECORDING, GEO),
               ["trajectory_time", "link_id", "link_entry_count", "link_exit_count", "on_link"], links)

    def observed(tick):
        end = tick + 5
        return [_cell1(end), 1], sum(_exit2(t) for t in range(tick, end))

    results = {name: [] for name in ("CTM", "PointQueue", "SpatialQueue", "LTM", "PW")}
    for tick in range(8):
        time = round(tick * 0.04, 2)
        cells, count = observed(tick)
        observed_rate = {"1": 0.0, "2": count / DT * 3600}
        common = {"link_id": 1, "trajectory_time": time, "actual_outflow": observed_rate}
        results["CTM"].append({**common, "cell_lengths_m": [40.0, 60.0], "new_occupancy": [1.0, 2.0],
                               "new_outflow": [0.0, 1 / DT * 3600], "next_occupancy": [cells[0] + echo_offset, cells[1]],
                               "dt_seconds": DT})
        results["PW"].append({**common, "cell_lengths": [40.0, 60.0], "new_densities": [0.025, 0.05],
                              "next_densities": [cells[0] / 40, cells[1] / 60], "outflow": [0.0, 2 / DT * 3600]})
        for name in ("PointQueue", "SpatialQueue", "LTM"):
            results[name].append({**common, "new_occupancy": 4.0, "new_outflow": 1 / DT * 3600,
                                  "next_occupancy": sum(cells), "link_length_m": 100.0})
    for name, model_rows in results.items():
        folder = cache / name
        folder.mkdir()
        path = folder / f"{RECORDING}_{GEO}_{HASH}.json"
        path.write_text(json.dumps(model_rows))
        settings = {"recording": RECORDING, "model": name, "geo_hash": GEO, "parameter_hash": HASH,
                    "dt_seconds": DT, "free_flow_speed_km_h": 15.0, "wave_speed_km_h": 10.0,
                    "jam_density_veh_km": 180.0, "capacity_veh_h": 3000.0, "cell_length_min_m": 40.0,
                    "cell_length_max_m": 60.0, "n_tasks": len(model_rows), "n_workers": 1}
        (folder / f"{path.name}.version.json").write_text(json.dumps({"settings": settings, "model_runtime_seconds": 1.0}))
    return cache, nodes


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_export_uses_preprocessing_observations_and_round_trips(tmp_path):
    cache, nodes = _fixture(tmp_path)
    out = tmp_path / "export"
    provenance = export_recording(RECORDING, out, cache_dir=cache, geo_hash=GEO, parameter_hash=HASH,
                                  links=(1,), step_s=DT, nodes_csv=nodes)
    assert provenance["observed_intervals"] == 2
    observations = _read(out / RECORDING / "observations.csv")
    assert [(row["interval_start_s"], row["interval_end_s"]) for row in observations] == [("0.00", "0.20"), ("0.20", "0.40")]
    assert [row["boundary_id"] for row in observations] == ["I2", "I2"]
    # Vehicles at the interval end: tick 5 -> 2 + 1, tick 10 -> 1 + 1. Exits during [0, 5) and [5, 10).
    assert [float(row["observed_link_vehicles"]) for row in observations] == [3.0, 2.0]
    assert [float(row["observed_boundary_count"]) for row in observations] == [1.0, 2.0]
    ctm = _read(out / RECORDING / "ctm.csv")
    assert len(ctm) == 4 and ctm[0]["predicted_boundary_count"] == "" and float(ctm[1]["predicted_boundary_count"]) == pytest.approx(1)
    assert [float(row["observed_cell_vehicles"]) for row in ctm[:2]] == [2.0, 1.0]
    pq = _read(out / RECORDING / "pq.csv")
    assert pq[0]["cell_id"] == "link" and float(pq[0]["cell_length_m"]) == 100
    boundaries = _read(out / RECORDING / "boundaries.csv")
    assert boundaries[0]["boundary_id"] == "I2"

    assert evaluate(out / "manifest.json", tmp_path / "matched") == 2
    matched = _read(tmp_path / "matched" / "matched_evaluation.csv")
    assert float(matched[0]["observed_density_veh_km"]) == pytest.approx(30)
    assert float(matched[0]["ctm_density_veh_km"]) == pytest.approx(30)
    assert float(matched[0]["pw_density_veh_km"]) == pytest.approx(40)
    assert float(matched[0]["ctm_flow_veh_h"]) == pytest.approx(18000)
    assert float(matched[0]["pw_flow_veh_h"]) == pytest.approx(36000)


def test_export_rejects_results_whose_echoed_observations_differ(tmp_path):
    cache, nodes = _fixture(tmp_path, echo_offset=1.0)
    with pytest.raises(ValueError, match="echoes observations"):
        export_recording(RECORDING, tmp_path / "export", cache_dir=cache, geo_hash=GEO, parameter_hash=HASH,
                         links=(1,), step_s=DT, nodes_csv=nodes)


def test_export_rejects_model_step_different_from_interval(tmp_path):
    cache, nodes = _fixture(tmp_path)
    with pytest.raises(ValueError, match="differs from the evaluation step"):
        export_recording(RECORDING, tmp_path / "export", cache_dir=cache, geo_hash=GEO, parameter_hash=HASH,
                         links=(1,), step_s=0.4, nodes_csv=nodes)


def test_export_rejects_boundary_counts_that_disagree_with_cell_occupancy(tmp_path):
    cache, nodes = _fixture(tmp_path, link_offset=1)
    with pytest.raises(ValueError, match="occupancy differs"):
        export_recording(RECORDING, tmp_path / "export", cache_dir=cache, geo_hash=GEO, parameter_hash=HASH,
                         links=(1,), step_s=DT, nodes_csv=nodes)
