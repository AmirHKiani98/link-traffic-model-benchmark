import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.matched import MODELS, evaluate


OBS_FIELDS = ["recording", "link_id", "interval_start_s", "interval_end_s", "boundary_id",
              "link_length_m", "observed_link_vehicles", "observed_boundary_count"]
PRED_FIELDS = ["recording", "link_id", "interval_start_s", "interval_end_s", "boundary_id",
               "cell_id", "cell_length_m", "predicted_cell_vehicles", "predicted_boundary_count",
               "observed_cell_vehicles"]


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixture(tmp_path, *, missing_last_pw=False):
    recording = "r1"
    observations = []
    for start in (0, 10):
        observations.append(dict(recording=recording, link_id="1", interval_start_s=start,
                                 interval_end_s=start + 10, boundary_id="downstream", link_length_m=100,
                                 observed_link_vehicles=10, observed_boundary_count=2))
    write_csv(tmp_path / "obs.csv", OBS_FIELDS, observations)
    model_paths = {}
    for model in MODELS:
        rows = []
        for start in (0, 10):
            if model == "pw" and start == 10 and missing_last_pw:
                continue
            for cell, length, vehicles, truth, count in (("1", 40, 3, 4, ""), ("2", 60, 8, 6, 3)):
                rows.append(dict(recording=recording, link_id="1", interval_start_s=start,
                                 interval_end_s=start + 10, boundary_id="downstream", cell_id=cell,
                                 cell_length_m=length, predicted_cell_vehicles=vehicles,
                                 predicted_boundary_count=count, observed_cell_vehicles=truth))
        name = f"{model}.csv"
        write_csv(tmp_path / name, PRED_FIELDS, rows)
        model_paths[model] = name
    manifest = {"recordings": [{"id": recording, "observations": "obs.csv", "models": model_paths}]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class MatchedEvaluationTests(unittest.TestCase):
    def test_matched_link_scores_and_separate_cell_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest = fixture(tmp_path, missing_last_pw=True)
            self.assertEqual(evaluate(manifest, tmp_path / "out"), 1)
            matched = read_csv(tmp_path / "out/matched_evaluation.csv")
            self.assertEqual(len(matched), 1)
            self.assertEqual(float(matched[0]["ctm_density_veh_km"]), 110)
            self.assertEqual(float(matched[0]["ctm_flow_veh_h"]), 1080)
            self.assertEqual(float(matched[0]["observed_density_veh_km"]), 100)
            self.assertEqual(float(matched[0]["observed_flow_veh_h"]), 720)
            self.assertEqual(float(matched[0]["row_weight"]), 1)
            scores = read_csv(tmp_path / "out/scores.csv")
            self.assertEqual(len([row for row in scores if row["scope"] == "pooled_row_weighted"]), 10)
            self.assertEqual(len([row for row in scores if row["scope"] == "pooled_equal_recording"]), 10)
            density_score = next(row for row in scores if row["scope"] == "pooled_row_weighted" and row["model"] == "ctm" and row["metric"] == "density_veh_km")
            self.assertEqual(float(density_score["rmse"]), 10)
            self.assertEqual(len(read_csv(tmp_path / "out/cell_analysis.csv")), 10)
            self.assertEqual(len(read_csv(tmp_path / "out/weights.csv")), 1)
            coverage = read_csv(tmp_path / "out/coverage.csv")
            self.assertEqual(next(row for row in coverage if row["source"] == "observations")["excluded_rows"], "1")

    def test_rejects_incomplete_cell_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest = fixture(tmp_path)
            rows = read_csv(tmp_path / "ltm.csv")
            rows[0]["cell_length_m"] = "35"
            write_csv(tmp_path / "ltm.csv", PRED_FIELDS, rows)
            with self.assertRaisesRegex(ValueError, "cell lengths do not sum|cell partition changes"):
                evaluate(manifest, tmp_path / "out")

    def test_rejects_legacy_ltm_without_occupancies(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest = fixture(tmp_path)
            (tmp_path / "ltm.csv").write_text("link_id,trajectory_time,k,q\n1,0,100,720\n")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                evaluate(manifest, tmp_path / "out")

    def test_recording_weights_use_matched_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest_path = fixture(tmp_path)
            manifest = json.loads(manifest_path.read_text())
            second = {"id": "r2", "observations": "obs2.csv", "models": {}}
            obs = read_csv(tmp_path / "obs.csv")[:1]
            obs[0]["recording"] = "r2"
            write_csv(tmp_path / "obs2.csv", OBS_FIELDS, obs)
            for model in MODELS:
                rows = read_csv(tmp_path / f"{model}.csv")[:2]
                for row in rows:
                    row["recording"] = "r2"
                write_csv(tmp_path / f"{model}2.csv", PRED_FIELDS, rows)
                second["models"][model] = f"{model}2.csv"
            manifest["recordings"].append(second)
            manifest_path.write_text(json.dumps(manifest))
            self.assertEqual(evaluate(manifest_path, tmp_path / "out"), 3)
            weights = read_csv(tmp_path / "out/weights.csv")
            self.assertEqual({row["recording"]: row["n"] for row in weights}, {"r1": "2", "r2": "1"})
            self.assertAlmostEqual(sum(float(row["row_weight_fraction"]) for row in weights), 1)
            self.assertEqual({row["recording"]: float(row["equal_recording_weight_fraction"]) for row in weights},
                             {"r1": 0.5, "r2": 0.5})
            recording_scores = [row for row in read_csv(tmp_path / "out/scores.csv") if row["scope"] == "recording"]
            self.assertEqual(len(recording_scores), 20)
            self.assertAlmostEqual(float(next(row for row in recording_scores if row["group"] == "r2")["weight_fraction"]), 1 / 3)


    def test_rejects_overlapping_observation_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest = fixture(tmp_path)
            rows = read_csv(tmp_path / "obs.csv")
            rows[1]["interval_start_s"] = "5"
            rows[1]["interval_end_s"] = "15"
            write_csv(tmp_path / "obs.csv", OBS_FIELDS, rows)
            with self.assertRaisesRegex(ValueError, "overlapping intervals"):
                evaluate(manifest, tmp_path / "out")

    def test_equal_recording_pool_averages_recording_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            manifest_path = fixture(tmp_path)
            manifest = json.loads(manifest_path.read_text())
            obs = read_csv(tmp_path / "obs.csv")[:1]
            obs[0]["recording"] = "r2"
            obs[0]["observed_link_vehicles"] = "8"
            write_csv(tmp_path / "obs2.csv", OBS_FIELDS, obs)
            second = {"id": "r2", "observations": "obs2.csv", "models": {}}
            for model in MODELS:
                rows = read_csv(tmp_path / f"{model}.csv")[:2]
                for row in rows:
                    row["recording"] = "r2"
                    row["observed_cell_vehicles"] = ""
                write_csv(tmp_path / f"{model}2.csv", PRED_FIELDS, rows)
                second["models"][model] = f"{model}2.csv"
            manifest["recordings"].append(second)
            manifest_path.write_text(json.dumps(manifest))
            evaluate(manifest_path, tmp_path / "out")
            scores = read_csv(tmp_path / "out/scores.csv")
            pick = lambda scope, group: next(row for row in scores if row["scope"] == scope and row["group"] == group
                                             and row["model"] == "ctm" and row["metric"] == "density_veh_km")
            # r1: two rows with error 10 veh/km; r2: one row with error 30 veh/km.
            self.assertAlmostEqual(float(pick("recording", "r1")["mae"]), 10)
            self.assertAlmostEqual(float(pick("recording", "r2")["mae"]), 30)
            self.assertAlmostEqual(float(pick("pooled_equal_recording", "ALL")["mae"]), 20)
            self.assertAlmostEqual(float(pick("pooled_equal_recording", "ALL")["rmse"]), (0.5 * 100 + 0.5 * 900) ** 0.5)
            self.assertAlmostEqual(float(pick("pooled_row_weighted", "ALL")["mae"]), 50 / 3)
            self.assertAlmostEqual(float(pick("pooled_equal_recording_link", "1")["mae"]), 20)
            self.assertAlmostEqual(float(pick("recording_link", "r2|1")["mae"]), 30)


if __name__ == "__main__":
    unittest.main()
