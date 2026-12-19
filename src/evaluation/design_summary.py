"""Pooled scores of several evaluation designs side by side.

Each design is a folder written by the primary pipeline (``tables/link_scores.csv``
and, optionally, ``tables/within_link.csv``). The summary lists, for each design,
metric, and weighting, every model's MAE and RMSE and the model order, so the
effect of each design choice on the ranking can be read in one table.

    python -m src.evaluation.design_summary \
        "fixed baseline=.cache/evaluation/protocol/baseline" \
        "cross-calibrated=.cache/evaluation/protocol/cross_calibrated" \
        --output summary.csv
"""

import argparse
from pathlib import Path

import pandas as pd


MODELS = ("CTM", "PQ", "SQ", "LTM", "PW")
WEIGHTINGS = {"pooled_equal_recording": "equal recording weights", "pooled_row_weighted": "row weights"}


def _order(values, tolerance=1e-9):
    """Models from lowest to highest value; equal values (to a relative 1e-9) are joined by '='."""
    ranked = sorted(values, key=lambda model: (values[model], MODELS.index(model) if model in MODELS else 0))
    text = ranked[0]
    for previous, model in zip(ranked, ranked[1:]):
        tie = abs(values[model] - values[previous]) <= tolerance * max(1.0, abs(values[previous]))
        text += (" = " if tie else " < ") + model
    return text


def summarize(designs):
    rows = []
    for label, folder in designs:
        scores = pd.read_csv(Path(folder) / "tables" / "link_scores.csv")
        for metric, part in scores.groupby("metric", sort=False):
            part = part.set_index("model")
            for prefix, weighting in WEIGHTINGS.items():
                mae = {model: float(part.loc[model, f"{prefix}_mae"]) for model in MODELS}
                rmse = {model: float(part.loc[model, f"{prefix}_rmse"]) for model in MODELS}
                rows.append({"design": label, "target": f"link {metric}", "weighting": weighting,
                             "n": int(part[f"{prefix}_n"].iloc[0]),
                             **{f"{model}_mae": mae[model] for model in MODELS},
                             **{f"{model}_rmse": rmse[model] for model in MODELS},
                             "order_mae": _order(mae), "order_rmse": _order(rmse)})
        within = Path(folder) / "tables" / "within_link.csv"
        if within.exists():
            table = pd.read_csv(within)
            table = table[table.recording == "POOLED_EQUAL_RECORDING"]
            # Mixed resolution: CTM and PW per cell, the others per link.
            native = table[table.prediction == "own cells"].set_index("model")
            link = scores[scores.metric == "density_veh_km"].set_index("model")
            mae = {model: float(native.loc[model, "per_cell_mae_veh_km"]) if model in native.index
                   else float(link.loc[model, "pooled_equal_recording_mae"]) for model in MODELS}
            rmse = {model: float(native.loc[model, "per_cell_rmse_veh_km"]) if model in native.index
                    else float(link.loc[model, "pooled_equal_recording_rmse"]) for model in MODELS}
            rows.append({"design": label, "target": "mixed: CTM/PW per cell, PQ/SQ/LTM per link (density_veh_km)",
                         "weighting": "equal recording weights", "n": int(native["n_cells"].iloc[0]),
                         **{f"{model}_mae": mae[model] for model in MODELS},
                         **{f"{model}_rmse": rmse[model] for model in MODELS},
                         "order_mae": _order(mae), "order_rmse": _order(rmse)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("designs", nargs="+", help="label=folder (split at the last =)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    designs = [tuple(item.rsplit("=", 1)) for item in args.designs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summarize(designs).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
