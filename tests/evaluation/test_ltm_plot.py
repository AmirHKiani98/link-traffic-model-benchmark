import json

from src.visualization.plotter import Plotter


def test_current_ltm_link_result_has_a_plot_path(tmp_path):
    row = {
        "link_id": 5,
        "next_occupancy": 2,
        "new_occupancy": 3,
        "link_length_m": 100,
        "actual_outflow": {"1": 10, "2": 20},
        "new_outflow": 15,
    }
    result_dir = tmp_path / "LTM"
    result_dir.mkdir()
    (result_dir / "sample_geo_params.json").write_text(json.dumps([row]))
    Plotter(str(tmp_path)).plot_ltm("sample", "params", "geo", "LTM")

    folder = tmp_path / "results" / "sample" / "LTM"
    assert (folder / "density_observed_vs_predicted.png").is_file()
    assert (folder / "flow_observed_vs_predicted.png").is_file()
