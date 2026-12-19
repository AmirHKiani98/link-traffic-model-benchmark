"""Speed-distribution figures (Figures 3 and 4)."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from src.evaluation.manuscript_figures import render_speed_distributions, speed_histograms  # noqa: E402


def _recording(path, speeds_by_link):
    rows = [{"track_id": index % 3, "link_id": link, "speed": speed}
            for link, speeds in speeds_by_link.items() for index, speed in enumerate(speeds)]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_shares_are_percentages_of_all_frames_on_the_link(tmp_path):
    file = _recording(tmp_path / "a.csv", {1: [0.0, 1.0, 3.0, 79.0, 90.0], 2: [10.0, 10.5], 3: [5.0], 4: [5.0]})
    edges, shares, summary = speed_histograms([file], ["A"])
    assert edges[0] == 0 and edges[-1] == 80 and np.allclose(np.diff(edges), 2)
    link1 = shares[("A", 1)]
    assert link1[0] == pytest.approx(40.0)          # 0 and 1 km/h fall in [0, 2)
    assert link1[1] == pytest.approx(20.0)          # 3 km/h
    assert link1[-1] == pytest.approx(20.0)         # 79 km/h
    assert link1.sum() == pytest.approx(80.0)       # the 90 km/h frame is outside the bars
    row = summary[summary.link_id == 1].iloc[0]
    assert row.frames == 5 and row.vehicles == 3
    assert row.mean_speed_km_h == pytest.approx(34.6)  # the mean includes every frame
    assert row.share_below_2_km_h_pct == pytest.approx(40.0)
    assert row.frames_above_80_km_h == 1 and row.max_speed_km_h == 90.0


def test_writes_one_panel_per_link_and_recording_and_two_previews(tmp_path):
    speeds = {link: [10.0 * link, 12.0 * link] for link in (1, 2, 3, 4)}
    files = [_recording(tmp_path / f"{name}.csv", speeds) for name in ("x", "y", "z")]
    out = tmp_path / "figures"
    summary = render_speed_distributions(files, ["X", "Y", "Z"], ["x", "y", "z"], out, tmp_path / "s.csv")
    for tag in ("x", "y", "z"):
        for link in (1, 2, 3, 4):
            assert (out / "speeds" / f"link{link}_{tag}.pdf").exists()
    assert (out / "speed_distributions_links_1_2.pdf").exists()
    assert (out / "speed_distributions_links_3_4.png").exists()
    assert len(summary) == 12 and (tmp_path / "s.csv").exists()


def test_missing_link_is_an_error(tmp_path):
    file = _recording(tmp_path / "a.csv", {1: [10.0], 2: [10.0], 3: [10.0]})
    with pytest.raises(ValueError, match="link 4"):
        speed_histograms([file], ["A"])
