"""The empirical diagram consumes the actual-data task schema."""

from src.visualization.plotter import Plotter


def test_empirical_fd_from_actual_cell_fields(tmp_path):
    rows = [
        {
            "link_id": 1,
            "cell_id": 1,
            "trajectory_time": i,
            "q_cell": 100 + 10 * i,
            "k_cell": 20 + i,
            "q_link": 100 + 10 * i,
            "k_link": 20 + i,
            "tl_status": 0 if i < 5 else 1,
        }
        for i in range(10)
    ]
    Plotter(cache_dir=str(tmp_path)).plot_actuals(rows)
    assert (tmp_path / "results" / "actuals" / "link_1_1.png").is_file()
    rows_for_last_link = [{**row, "link_id": 5} for row in rows]
    Plotter(cache_dir=str(tmp_path)).plot_actuals(rows_for_last_link, recording="d1_20181030_0800_0830")
    assert (tmp_path / "results" / "actuals" / "d1_20181030_0800_0830" / "link_5_1.png").is_file()


def test_empirical_fd_handles_long_initial_unknown_signal(tmp_path):
    rows = [{"link_id": 1, "cell_id": 1, "trajectory_time": i * 0.04,
             "q_cell": i * 2, "k_cell": i, "tl_status": None if i < 101 else 1}
            for i in range(110)]
    Plotter(cache_dir=str(tmp_path)).plot_actuals(rows)
    assert (tmp_path / "results" / "actuals" / "link_1_1.png").is_file()
