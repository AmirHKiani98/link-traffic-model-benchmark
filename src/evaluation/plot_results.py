"""Render publication-ready figures from the matched evaluation reports."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODELS = ("CTM", "PointQueue", "SpatialQueue", "LTM", "PW")
LABELS = ("CTM", "Point queue", "Spatial queue", "LTM", "PW")
METRICS = (
    ("density_veh_km", "Link density MAE (veh/km)"),
    ("downstream_flow_veh_h", "Downstream flow MAE (veh/h)"),
)
COLORS = ("#4477AA", "#EE6677", "#228833")


def _read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _save(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def render(evaluation_dir, output_dir):
    evaluation_dir = Path(evaluation_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    periods = sorted(path for path in evaluation_dir.iterdir()
                     if path.is_dir() and (path / "scores.csv").is_file())
    if not periods:
        raise ValueError("No per-recording scores.csv files found")
    labels = [f"Oct {int(period.name[-2:])}" for period in periods]
    score_rows = [_read_rows(period / "scores.csv") for period in periods]

    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    x = np.arange(len(MODELS))
    width = 0.8 / len(periods)
    for ax, (metric, ylabel) in zip(axes, METRICS):
        counts = []
        for index, (period, rows) in enumerate(zip(periods, score_rows)):
            values = []
            for model in MODELS:
                matched = [row for row in rows if row["model"] == model and row["metric"] == metric]
                if len(matched) != 1:
                    raise ValueError(f"Expected one {model} {metric} score for {period.name}")
                values.append(float(matched[0]["mae"]))
            counts.append(int(next(row for row in rows if row["metric"] == metric)["n"]))
            ax.bar(x - 0.4 + width * (index + 0.5), values, width,
                   color=COLORS[index % len(COLORS)], label=labels[index])
        ax.set_xticks(x, LABELS, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_title("Link density" if metric == "density_veh_km" else "Downstream flow")
        sample_note = "; ".join(f"{label}: n={count:,}" for label, count in zip(labels, counts))
        ax.text(0.5, -0.30, sample_note, transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
    axes[0].legend(title="Recording", frameon=False)
    fig.suptitle("Retrospective one-step model errors, 2018 recordings", fontsize=15)
    _save(fig, output_dir / "five_model_mae")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    for ax, (metric, ylabel) in zip(axes, METRICS):
        estimates = []
        low = []
        high = []
        descriptions = []
        for label, period in zip(labels, periods):
            rows = _read_rows(period / "paired_hac.csv")
            matched = [row for row in rows if row["model_a"] == "CTM" and
                       row["model_b"] == "PW" and row["metric"] == metric]
            if len(matched) != 1:
                raise ValueError(f"Expected one CTM/PW {metric} interval for {period.name}")
            row = matched[0]
            estimates.append(float(row["mean_abs_error_difference"]))
            low.append(float(row["ci95_low"]))
            high.append(float(row["ci95_high"]))
            descriptions.append(f"{label} (n={int(row['n_times']):,}, {row['n_links']} links)")
        y = np.arange(len(periods))
        ax.errorbar(estimates, y,
                    xerr=[np.array(estimates) - low, np.array(high) - estimates],
                    fmt="o", color="#4477AA", ecolor="#4477AA", capsize=4)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(y, descriptions)
        ax.invert_yaxis()
        ax.set_xlabel(f"CTM − PW absolute-error difference ({'veh/km' if metric == 'density_veh_km' else 'veh/h'})")
        ax.set_title("Link density" if metric == "density_veh_km" else "Downstream flow")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Paired differences with 95% Newey–West intervals", fontsize=14)
    fig.text(0.5, -0.02, "Positive values favor PW. Bartlett bandwidth: 125 trajectory frames (5 s).",
             ha="center", fontsize=9)
    _save(fig, output_dir / "ctm_vs_pw_paired_intervals")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", default=".cache/evaluation")
    parser.add_argument("--output-dir", default=".cache/evaluation/figures")
    args = parser.parse_args()
    print(render(args.evaluation_dir, args.output_dir))


if __name__ == "__main__":
    main()
