"""Figures in the manuscript's panel format, using verified matched observations."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

MODELS = ("ctm", "pq", "sq", "ltm", "pw")
MODEL_LABELS = {"ctm": "CTM", "pq": "Point queue", "sq": "Spatial queue", "ltm": "LTM", "pw": "PW"}
METRICS = (("density_veh_km", "veh/km", "link density"), ("flow_veh_h", "veh/h", "downstream flow"))


def _save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def render_heatmaps(matched_csv, recording, recording_label, output_dir):
    """Five-model, four-link error panels from the primary matched sample.

    Each pixel is the absolute error of one non-overlapping interval on one
    link, read from ``matched_evaluation.csv``; panel titles give the MAE over
    the same rows, so the figure and the score table rank models identically.
    """
    matched_csv = Path(matched_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(matched_csv)
    frame = frame[frame["recording"] == recording].sort_values(["interval_start_s", "link_id"])
    if frame.empty:
        raise ValueError(f"No matched rows for {recording} in {matched_csv}")
    links = sorted(frame["link_id"].unique().tolist())
    starts = np.sort(frame["interval_start_s"].unique())
    durations = (frame["interval_end_s"] - frame["interval_start_s"]).unique()
    if len(durations) != 1:
        raise ValueError("Heatmap intervals must have one length")
    step = float(durations[0])
    if len(starts) > 1 and (np.diff(starts) < step - 1e-7).any():
        raise ValueError("Heatmap intervals overlap; use the primary non-overlapping sample")
    if len(frame) != len(starts) * len(links):
        raise ValueError("Every interval start needs every link")
    row_index = np.round((frame["interval_start_s"].to_numpy() - starts[0]) / step).astype(int)
    col_index = np.searchsorted(links, frame["link_id"].to_numpy())
    n_rows = int(row_index.max()) + 1
    cell_rows = []
    for metric, unit, title in METRICS:
        matrices, mae = {}, {}
        for model in MODELS:
            error = (frame[f"{model}_{metric}"] - frame[f"observed_{metric}"]).abs().to_numpy()
            matrix = np.full((n_rows, len(links)), np.nan)
            matrix[row_index, col_index] = error
            matrices[model] = matrix
            mae[model] = float(error.mean())
            for start, link, value in zip(frame["interval_start_s"], frame["link_id"], error):
                cell_rows.append({"recording": recording, "metric": metric, "model": model,
                                  "link_id": int(link), "interval_start_s": float(start),
                                  "interval_s": step, "abs_error": float(value)})
        all_values = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrices.values()])
        vmax = float(np.percentile(all_values, 95))
        fig = plt.figure(figsize=(8.2, 9.3))
        grid = fig.add_gridspec(3, 4, left=0.10, right=0.82, top=0.91,
                               bottom=0.13, hspace=0.30, wspace=0.35)
        axes = [fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:]),
                fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2:]),
                fig.add_subplot(grid[2, 1:3])]
        extent = (0.5, len(links) + 0.5, starts[0], starts[0] + step * n_rows)
        for index, (model, ax) in enumerate(zip(MODELS, axes)):
            image = ax.imshow(matrices[model], origin="lower", aspect="auto", interpolation="nearest",
                              extent=extent, vmin=0, vmax=vmax, cmap="Reds")
            ax.set_title(f"{MODEL_LABELS[model]} (MAE {mae[model]:.3g} {unit})", fontsize=10)
            ax.set_xticks(range(1, len(links) + 1), [f"Link {link}" for link in links])
            ax.tick_params(axis="x", labelsize=8)
            ax.tick_params(axis="y", labelsize=8)
            if index in (0, 2, 4):
                ax.set_ylabel("Interval start (s)", fontsize=9)
            else:
                ax.set_yticklabels([])
        cbar_axis = fig.add_axes([0.86, 0.27, 0.025, 0.52])
        cbar = fig.colorbar(image, cax=cbar_axis)
        cbar.set_label(f"|error| ({unit})", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        fig.suptitle(f"{recording_label}: {title} error", fontsize=13)
        fig.text(0.5, 0.035,
                 f"{len(starts)} non-overlapping {step:g} s intervals per link ({starts[0]:g}–{starts[-1] + step:g} s); "
                 f"pixel = absolute error of one interval.\n"
                 f"Shared 0–{vmax:.3g} {unit} scale (95th percentile cap; larger errors saturate). "
                 "Same rows as the matched score table.",
                 ha="center", va="top", fontsize=9)
        stem = "density" if metric == "density_veh_km" else "flow"
        _save(fig, output_dir / f"{stem}_error_heatmaps_{recording}")
    with (output_dir / f"heatmap_cells_{recording}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cell_rows[0]))
        writer.writeheader()
        writer.writerows(cell_rows)


def render_empirical_fd(density_entry_exit_csv, recording_label, output_dir):
    """Local 5-second flow–density observations at mid-link and near the exit."""
    source = Path(density_entry_exit_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped = (
        pl.scan_csv(source)
        .filter(pl.col("link_id").is_between(1, 4))
        .with_columns((pl.col("trajectory_time") / 5).floor().cast(pl.Int64).alias("time_block"))
        .group_by(["link_id", "cell_id", "time_block"])
        .agg(pl.len().alias("frames"),
             (pl.col("density").mean() * 1000).alias("density_veh_km"),
             (pl.col("exit_count").sum() * 720).alias("flow_veh_h"))
        .filter(pl.col("frames") >= 100)
        .collect()
    )
    last_cells = grouped.group_by("link_id").agg(pl.col("cell_id").max()).to_dict(as_series=False)
    last_by_link = dict(zip(last_cells["link_id"], last_cells["cell_id"]))
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.1), sharex=True, sharey=True,
                             layout="constrained")
    selected_rows = []
    for link, ax in zip(range(1, 5), axes.flat):
        last = int(last_by_link[link])
        middle = max(1, (last + 1) // 2)
        for cell, label, color, marker in ((middle, f"Middle cell ({middle})", "#4477AA", "o"),
                                            (last, f"Exit cell ({last})", "#CC6677", "s")):
            rows = grouped.filter((pl.col("link_id") == link) & (pl.col("cell_id") == cell))
            ax.scatter(rows["density_veh_km"], rows["flow_veh_h"],
                       color=color, marker=marker, s=16, alpha=0.55, label=label)
            selected_rows.extend(rows.with_columns(pl.lit(label).alias("position")).iter_rows(named=True))
        ax.set_title(f"Link {link}")
        ax.set_xlabel("Observed cell density (veh/km)")
        ax.set_ylabel("Observed cell-exit flow (veh/h)")
        ax.grid(alpha=0.25)
        if link == 1:
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Empirical flow–density observations: {recording_label}", fontsize=13)
    fig.text(0.5, -0.025,
             "Nonoverlapping 5 s bins; cell mean occupancy density and exits during the same bin.\n"
             "Points are observations, not a fitted FD. Signal phase is not independently measured.",
             ha="center", va="top", fontsize=9)
    _save(fig, output_dir / f"empirical_fd_{source.name.split('_density_entry_exit')[0]}")
    with (output_dir / f"empirical_fd_points_{source.name.split('_density_entry_exit')[0]}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected_rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)


SPEED_LINKS = (1, 2, 3, 4)
SPEED_BAR, SPEED_INK, SPEED_SECONDARY, SPEED_GRID = "#4a7fa8", "#191919", "#666666", "#e6e6e6"


def speed_histograms(files, labels, links=SPEED_LINKS, bin_width=2.0, max_speed=80.0):
    """Speed shares and summary statistics of through traffic, per recording and link.

    ``files`` are the ``*_fully_process_vehicles_*.csv`` caches, which hold only
    the through vehicles that are modelled and scored. Every 0.04-s frame of a
    vehicle on a link is one observation, so the shares describe frames, not
    independent vehicles. Shares are percentages of all frames on the link; the
    bars of a panel sum to 100% minus the share above ``max_speed``.
    """
    edges = np.arange(0.0, max_speed + bin_width / 2, bin_width)
    shares, rows = {}, []
    for file, label in zip(files, labels):
        data = pd.read_csv(file, usecols=["track_id", "link_id", "speed"])
        for link in links:
            part = data[data["link_id"] == link].dropna(subset=["speed"])
            speed = part["speed"].to_numpy(dtype=float)
            if speed.size == 0:
                raise ValueError(f"No speed observations on link {link} in {file}")
            counts, _ = np.histogram(speed, bins=edges)
            shares[(label, link)] = 100.0 * counts / speed.size
            rows.append({"recording": label, "source": Path(file).name, "link_id": link,
                         "vehicles": int(part["track_id"].nunique()), "frames": int(speed.size),
                         "mean_speed_km_h": float(speed.mean()), "median_speed_km_h": float(np.median(speed)),
                         f"share_below_{bin_width:g}_km_h_pct": float(100.0 * (speed < bin_width).mean()),
                         f"frames_above_{max_speed:g}_km_h": int((speed > max_speed).sum()),
                         "max_speed_km_h": float(speed.max())})
    return edges, shares, pd.DataFrame(rows)


def _speed_panel(ax, edges, share, mean, top, title=None):
    ax.bar(edges[:-1], share, width=np.diff(edges), align="edge", color=SPEED_BAR,
           edgecolor="white", linewidth=0.5, zorder=2)
    ax.axvline(mean, color=SPEED_INK, linestyle=(0, (4, 2)), linewidth=0.9, zorder=3)
    ax.text(mean + 1.2, top * 0.97, f"mean {mean:.1f} km/h", color=SPEED_INK, ha="left", va="top", fontsize=7.5)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, top)
    ax.yaxis.grid(True, color=SPEED_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=SPEED_SECONDARY, labelcolor=SPEED_INK, length=3)
    if title:
        ax.set_title(title, loc="left", fontsize=8, color=SPEED_INK)


def render_speed_distributions(files, labels, tags, output_dir, summary_csv=None, links=SPEED_LINKS):
    """Figures 3 and 4: speed distributions of through traffic on links 1-4.

    Writes one PDF per recording and link (``speeds/link{n}_{tag}.pdf``) for the
    manuscript's subfigure layout, and combined previews of Figure 3 (links 1-2)
    and Figure 4 (links 3-4) whose columns are the first two recordings, with
    panels labelled "(a) <recording>: link 1", "(b) <recording>: link 1", and
    so on. All panels share one vertical scale.
    """
    if not (len(files) == len(labels) == len(tags)) or len(files) < 2:
        raise ValueError("Give at least two files, with one label and one tag per file")
    output_dir = Path(output_dir)
    (output_dir / "speeds").mkdir(parents=True, exist_ok=True)
    edges, shares, summary = speed_histograms(files, labels, links)
    top = float(np.ceil(max(float(share.max()) for share in shares.values()) * 1.12))
    means = {(row.recording, row.link_id): row.mean_speed_km_h for row in summary.itertuples()}
    style = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    with plt.rc_context(style):
        for label, tag in zip(labels, tags):
            for link in links:
                fig, ax = plt.subplots(figsize=(3.4, 2.1))
                _speed_panel(ax, edges, shares[(label, link)], means[(label, link)], top)
                ax.set_xlabel("Speed (km/h)", color=SPEED_INK)
                ax.set_ylabel("Share of frames (%)", color=SPEED_INK)
                fig.tight_layout()
                _save(fig, output_dir / "speeds" / f"link{link}_{tag}")
        for pair in (links[0:2], links[2:4]):
            fig, axes = plt.subplots(len(pair), 2, figsize=(7.2, 2.25 * len(pair) + 0.2), sharex=True, sharey=True)
            for row, link in enumerate(pair):
                for column, label in enumerate(labels[:2]):
                    letter = chr(97 + 2 * row + column)
                    _speed_panel(axes[row][column], edges, shares[(label, link)], means[(label, link)], top,
                                 title=f"({letter}) {label}: link {link}")
            for ax in axes[-1]:
                ax.set_xlabel("Speed (km/h)", color=SPEED_INK)
            for ax in axes[:, 0]:
                ax.set_ylabel("Share of frames (%)", color=SPEED_INK)
            fig.tight_layout()
            _save(fig, output_dir / f"speed_distributions_links_{pair[0]}_{pair[-1]}")
    summary_csv = Path(summary_csv) if summary_csv else output_dir / "speed_distributions.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_csv, index=False)
    return summary


SENSITIVITY_AXES = (("uf", "Free-flow speed $u_f$ (km/h)"), ("w", "Wave speed $w$ (km/h)"),
                    ("kj", "Jam density $K_j$ (veh/km)"), ("q", "Capacity $Q$ (1,000 veh/h)"))
# Series, label, colour, marker, line width, marker size. PQ / SQ is drawn first and wider, so that
# where its slice coincides with LTM's both colours remain visible.
SENSITIVITY_SERIES = (("pq_sq", "PQ / SQ", "#f47230", "s", 3.2, 6.0), ("ltm", "LTM", "#00b894", "^", 1.3, 4.5),
                      ("ctm", "CTM", "#257de0", "o", 1.5, 4.5))
CALIBRATION_NAMES = {"uf": "free_flow_speed_km_h", "w": "wave_speed_km_h", "kj": "jam_density_veh_km",
                     "q": "capacity_veh_h"}


def sensitivity_slices(calibration_dir, recordings):
    """One-at-a-time slices of each calibration grid through the selected point.

    Every slice varies one parameter and holds the model's other parameters at
    the values selected on that recording, so each slice has its minimum at the
    selected value. PQ and SQ form one series: PQ supplies the free-flow-speed
    and capacity slices, SQ the jam-density slice. At SQ's selected jam density
    its predictions equal PQ's (checked), so their other slices coincide.
    """
    rows = []
    for recording in recordings:
        directory = Path(calibration_dir) / recording
        report = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
        for series, model, axes in (("ctm", "ctm", ("uf", "w", "kj", "q")), ("pq_sq", "pq", ("uf", "q")),
                                    ("pq_sq", "sq", ("kj",)), ("ltm", "ltm", ("uf", "w", "kj", "q"))):
            grid = pd.read_csv(directory / f"{model}_grid.csv")
            selected = report["models"][model]["selected"]
            model_axes = [axis for axis in CALIBRATION_NAMES if axis in grid.columns]
            for axis in axes:
                mask = pd.Series(True, index=grid.index)
                for other in model_axes:
                    if other != axis:
                        mask &= grid[other] == selected[CALIBRATION_NAMES[other]]
                part = grid[mask].sort_values(axis)
                for record in part.itertuples():
                    value = getattr(record, axis)
                    rows.append({"calibration_recording": recording, "series": series, "model": model,
                                 "parameter": CALIBRATION_NAMES[axis], "value": value,
                                 "density_mae_veh_km": record.density_mae_veh_km,
                                 "flow_mae_veh_h": record.flow_mae_veh_h,
                                 "selected": value == selected[CALIBRATION_NAMES[axis]]})
    return pd.DataFrame(rows)


def render_sensitivity(calibration_dir, recordings, labels, output_dir, link_scores=None):
    """Replacement for Figures 9–11: density MAE along one-parameter slices, in veh/km."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    slices = sensitivity_slices(calibration_dir, recordings)
    slices.to_csv(output_dir / "calibration_sensitivity.csv", index=False)
    reference = {}
    if link_scores is not None:
        scores = pd.read_csv(link_scores)
        pw = scores[(scores.model == "PW") & (scores.metric == "density_veh_km")]
        reference = {recording: float(pw[f"{recording}_mae"].iloc[0]) for recording in recordings}
    ink, secondary, grid_ink = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig, axes = plt.subplots(len(recordings), len(SENSITIVITY_AXES), figsize=(7.2, 1.9 * len(recordings) + 0.5),
                             sharey=True, squeeze=False)
    top = max(16.0, float(slices.density_mae_veh_km.max()) * 1.05)
    for row, (recording, label) in enumerate(zip(recordings, labels)):
        for column, (axis, axis_label) in enumerate(SENSITIVITY_AXES):
            ax = axes[row][column]
            name = CALIBRATION_NAMES[axis]
            if recording in reference:
                ax.axhline(reference[recording], color="#9c9c9c", linewidth=1.0, zorder=1)
            for series, _, color, marker, width, size in SENSITIVITY_SERIES:
                part = slices[(slices.calibration_recording == recording) & (slices.series == series) &
                              (slices.parameter == name)]
                if part.empty:
                    continue
                ax.plot(part.value, part.density_mae_veh_km, color=color, linewidth=width, marker=marker,
                        markersize=size, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
                chosen = part[part.selected]
                ax.plot(chosen.value, chosen.density_mae_veh_km, linestyle="none", marker=marker, markersize=7.5,
                        color=color, markeredgecolor=ink, markeredgewidth=0.9, zorder=4)
            if axis == "q":
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(FixedLocator([1000, 2000, 3000, 6000, 12000]))
                ax.xaxis.set_minor_locator(NullLocator())
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}"))
            ax.set_ylim(0, top)
            ax.yaxis.grid(True, color=grid_ink, linewidth=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#9c9c9c")
            ax.tick_params(colors=secondary, labelcolor=ink, length=3)
            if row == len(recordings) - 1:
                ax.set_xlabel(axis_label, color=ink)
            if column == 0:
                ax.set_ylabel(f"{label}\nDensity MAE (veh/km)", color=ink)
            ax.set_title(f"({chr(97 + row * len(SENSITIVITY_AXES) + column)})", loc="left", fontsize=8, color=ink)
    handles = [Line2D([], [], color=color, marker=marker, linewidth=width, markersize=size, markeredgecolor="white",
                      label=name) for _, name, color, marker, width, size in reversed(SENSITIVITY_SERIES)]
    handles.append(Line2D([], [], color=ink, marker="o", linestyle="none", markersize=6, markerfacecolor="white",
                          markeredgecolor=ink, label="selected value"))
    if reference:
        handles.append(Line2D([], [], color="#9c9c9c", linewidth=1.0, label="PW (no calibrated parameters)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, output_dir / "calibration_sensitivity")
    return slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    heatmaps = sub.add_parser("heatmaps", help="Error panels from matched_evaluation.csv")
    heatmaps.add_argument("source", help="matched_evaluation.csv from src.evaluation.matched")
    heatmaps.add_argument("--recording", required=True)
    heatmaps.add_argument("--label", required=True)
    heatmaps.add_argument("--output-dir", default=".cache/evaluation/manuscript_figures")
    fd = sub.add_parser("fd")
    fd.add_argument("source")
    fd.add_argument("--label", required=True)
    fd.add_argument("--output-dir", default=".cache/evaluation/manuscript_figures")
    speeds = sub.add_parser("speeds", help="Figures 3-4 from the through-traffic caches")
    speeds.add_argument("files", nargs="+", help="*_fully_process_vehicles_*.csv, one per recording")
    speeds.add_argument("--labels", nargs="+", required=True, help="panel label of each recording")
    speeds.add_argument("--tags", nargs="+", required=True, help="file-name tag of each recording")
    speeds.add_argument("--summary", default=None, help="CSV of per-link statistics")
    speeds.add_argument("--output-dir", default=".cache/evaluation/manuscript_figures")
    sensitivity = sub.add_parser("sensitivity", help="Replacement for Figures 9-11 from the calibration grids")
    sensitivity.add_argument("calibration_dir")
    sensitivity.add_argument("--recordings", nargs="+", required=True)
    sensitivity.add_argument("--labels", nargs="+", required=True)
    sensitivity.add_argument("--link-scores", default=None, help="link_scores.csv, to draw PW's density MAE")
    sensitivity.add_argument("--output-dir", default=".cache/evaluation/manuscript_figures")
    args = parser.parse_args()
    if args.command == "sensitivity":
        render_sensitivity(args.calibration_dir, args.recordings, args.labels, args.output_dir, args.link_scores)
    elif args.command == "heatmaps":
        render_heatmaps(args.source, args.recording, args.label, args.output_dir)
    elif args.command == "fd":
        render_empirical_fd(args.source, args.label, args.output_dir)
    else:
        render_speed_distributions(args.files, args.labels, args.tags, args.output_dir, args.summary)


if __name__ == "__main__":
    main()
