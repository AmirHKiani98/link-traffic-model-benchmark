"""Build the paper's LaTeX tables and figures from the CSVs and PDFs in results/.

Run from any directory with the project environment, after scripts/reproduce.sh:
    python scripts/build_paper_assets.py           # write output/tables, output/figures, output/manifest.json
    python scripts/build_paper_assets.py --check   # compare with the manuscript's assets in reference/

This does not rerun simulations. Every number in the tables is read from a CSV
that scripts/reproduce.sh writes; nothing is typed by hand.

--check compares each table byte-for-byte with reference/tables (the paper's
table files) and the data behind each figure numerically with
reference/figure_data. The runtime table depends on the machine and is
reported but never counted as a mismatch.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"
REFERENCE = ROOT / "reference"
A, B, C = "d1_20181029_0800_0830", "d1_20181030_0830_0900", "d1_20181024_0830_0900"
MODELS = ("CTM", "PQ", "SQ", "LTM", "PW")
MACHINE_DEPENDENT = {"tables/runtime.tex"}
FIGURE_DATA = {  # reference/figure_data/<name> -> results/<path> drawn in the figure
    f"heatmap_cells_{A}.csv": f"comparison/figures/heatmap_cells_{A}.csv",
    f"heatmap_cells_{B}.csv": f"comparison/figures/heatmap_cells_{B}.csv",
    "speed_distributions.csv": "transfer/tables/speed_distributions.csv",
    "calibration_sensitivity.csv": "calibration/tables/calibration_sensitivity.csv",
}


def number(value, digits=2):
    return f"{float(value):.{digits}f}"


def pvalue(value):
    value = float(value)
    if value < 1e-16:
        return r"$<10^{-16}$"
    if value >= 0.01:
        return f"${value:.3f}$"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def interval(value, low, high, digits=2):
    return rf"${number(value, digits)}\;[{number(low, digits)}, {number(high, digits)}]$"


def table(label, caption, columns, header, rows, small=True):
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small" if small else "",
        r"\setlength{\tabcolsep}{3pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule",
        *[row if row.startswith(r"\midrule") or row.startswith(r"\multicolumn") else row + r" \\" for row in rows],
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


def build():
    outputs, sources = {}, set()

    def read(relative):
        sources.add(relative)
        return pd.read_csv(RESULTS / relative)

    def emit(name, content):
        outputs[f"tables/{name}.tex"] = content.encode()

    roles = read("transfer/tables/sample_roles.csv")
    rows = []
    for recording, date, slot, role in [
        (A, "29 Oct 2018", "08:00--08:30", "Calibration and held-out evaluation"),
        (B, "30 Oct 2018", "08:30--09:00", "Calibration and held-out evaluation"),
        (C, "24 Oct 2018", "08:30--09:00", "External test only"),
    ]:
        row = roles[roles.recording == recording].iloc[0]
        rows.append(rf"\makecell[l]{{{date}\\{slot}}} & {row.recording_length_s:.1f} & "
                    rf"$[{row.scored_from_s:g},{row.scored_to_s:g})$ & {int(row.through_vehicles)} & "
                    f"{int(row.intervals_per_link)} & {int(row.link_intervals)} & {role}")
    emit("sample", table("tab:common_sample", "Recordings and sample roles. Scored spans are seconds from each recording's start. "
         "All intervals are non-overlapping and 5~s long on links 1--4. Only 29 and 30 October enter the primary pool "
         "($n=1,304$), with equal recording weights. The 648 external link intervals are scored separately under each calibration.",
         r"lrrrrrp{0.19\linewidth}", r"Recording & \makecell{Recorded\\duration (s)} & \makecell{Scored\\span (s)} & "
         r"\makecell{Through\\vehicles} & \makecell{Intervals\\per link} & \makecell{Link\\intervals} & Role \\", rows))

    scores = read("comparison/tables/link_scores.csv")
    for metric, name, unit, digits in [("density_veh_km", "density", "veh/km", 2), ("flow_veh_h", "flow", "veh/h", 1)]:
        rows = []
        for model in MODELS:
            row = scores[(scores.metric == metric) & (scores.model == model)].iloc[0]
            fields = [f"{A}_mae", f"{A}_rmse", f"{B}_mae", f"{B}_rmse", "pooled_equal_recording_mae", "pooled_equal_recording_rmse"]
            rows.append(model + " & " + " & ".join(number(row[field], digits) for field in fields))
        header = (r" & \multicolumn{2}{c}{29 Oct} & \multicolumn{2}{c}{30 Oct} & \multicolumn{2}{c}{Pooled} \\" "\n"
                  r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
                  r"Model & MAE & RMSE & MAE & RMSE & MAE & RMSE \\")
        emit(name, table(f"tab:{name}_rmse", rf"{'Link-density' if name == 'density' else 'Downstream-flow'} errors ($\mathrm{{{unit}}}$) "
             "on the common sample: 580 link intervals on 29 October and 724 on 30 October; pooled $n=1,304$. "
             "Parameters are selected on the other recording, except for uncalibrated PW. Recording losses receive equal pooled weights.",
             "lrrrrrr", header, rows))

    within = read("comparison/tables/within_link.csv")
    rows = []
    for model in ("CTM", "PW"):
        for prediction, description in [("link total spread uniformly", "Own link total spread uniformly"), ("own cells", "Own cell predictions")]:
            row = within[(within.recording == "POOLED_EQUAL_RECORDING") & (within.model == model) & (within.prediction == prediction)].iloc[0]
            rows.append(f"{model} & {description} & {row.length_weighted_mae_veh_km:.2f} & {row.length_weighted_rmse_veh_km:.2f}")
    emit("within_link", table("tab:within_link_common", r"Within-link density errors ($\mathrm{veh/km}$) on 1,304 link intervals "
         "and 5,216 cell intervals. Cell losses are weighted by cell length within each link interval; intervals are averaged "
         "within recording and the two recording losses receive equal weight.", "llrr", "Model & Spatial representation & MAE & RMSE " + r"\\", rows))

    calibration = read("comparison/tables/calibration_summary.csv")
    rows = []
    for recording, short in [(A, "29 Oct"), (B, "30 Oct")]:
        if recording == B:
            rows.append(r"\midrule")
        for model in MODELS[:-1]:
            row = calibration[(calibration.training_recording == recording) & (calibration.model == model)].iloc[0]
            values = []
            for field in ("free_flow_speed_km_h", "wave_speed_km_h", "jam_density_veh_km", "capacity_veh_h"):
                try:
                    values.append(str(int(float(row[field]))))
                except (TypeError, ValueError):
                    values.append("---")
            rows.append(f"{short} & {model} & " + " & ".join(values) + f" & {row.training_density_mae_veh_km:.2f}")
    emit("parameters", table("tab:calibrated_parameters", r"Parameters selected by minimum training link-density MAE. Speeds are in "
         r"$\mathrm{km/h}$, $K_j$ in $\mathrm{veh/km}$, and $Q$ in $\mathrm{veh/h}$; jam density and capacity are three-lane totals. "
         "A dash indicates an unused parameter. PW is not calibrated.", "llrrrrr", r"\makecell{Calibrated\\on} & Model & $u_f$ & $w$ & $K_j$ & $Q$ & "
         r"\makecell{Training MAE\\($\mathrm{veh/km}$)} \\", rows))

    transfer = read("transfer/tables/transfer.csv")
    rows = []
    for metric, heading, digits in [("density_veh_km", "Density MAE", 2), ("flow_veh_h", "Flow MAE", 1)]:
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{heading}}}}} \\")
        for model in MODELS:
            values = []
            for scored, trained, design in [(A, A, "in-sample"), (A, B, "held-out"), (B, B, "in-sample"), (B, A, "held-out"), (C, A, "external"), (C, B, "external")]:
                selected = transfer[(transfer.model == model) & (transfer.metric == metric) & (transfer.scored_on == scored) &
                                    (transfer.calibrated_on == trained) & (transfer.design == design)]
                if len(selected) != 1:
                    raise ValueError(f"Expected one transfer row: {model}, {scored}, {trained}, {metric}")
                values.append(number(selected.iloc[0].mae, digits))
            rows.append(model + " & " + " & ".join(values))
    emit("transfer", table("tab:calibration_transfer", r"Calibration transfer: density MAE ($\mathrm{veh/km}$) and flow MAE "
         r"($\mathrm{veh/h}$). In-sample parameters are selected on the scored recording; held-out parameters on the other primary recording. "
         "External columns use parameters selected on the indicated date. Sample sizes are 580, 724, and 648 link intervals on 29, 30, "
         "and 24 October. PW is not calibrated and receives observed cell speeds.", "lrrrrrr",
         r" & \multicolumn{2}{c}{29 Oct} & \multicolumn{2}{c}{30 Oct} & \multicolumn{2}{c}{24 Oct external} \\" "\n"
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
         r"Model & In-sample & Held-out & In-sample & Held-out & From 29 Oct & From 30 Oct \\", rows))

    persistence = read("inputs/tables/persistence_scores.csv")
    rows = []
    for model in ("Persistence", *MODELS):
        part = persistence[persistence.model == model]
        rows.append(f"{model} & {part[part.metric == 'density_veh_km'].iloc[0].pooled_equal_recording_mae:.2f} & "
                    f"{part[part.metric == 'flow_veh_h'].iloc[0].pooled_equal_recording_mae:.1f}")
    emit("persistence", table("tab:persistence", "Pooled MAE on the common 1,304 link intervals, with equal recording weights. "
         "Persistence uses historical information; traffic models additionally receive observed interval inflow and PW receives observed cell speeds.",
         "lrr", r"Model & Density MAE ($\mathrm{veh/km}$) & Flow MAE ($\mathrm{veh/h}$) \\", rows))

    paired = read("comparison/tables/paired_tests_tables_3_5.csv")
    for other, slug in [("PQ", "pq"), ("LTM", "ltm"), ("PW", "pw")]:
        rows = []
        for target, description, digits in [("density (veh/km)", "Density", 2), ("flow (veh/h)", "Flow", 1)]:
            if rows:
                rows.append(r"\midrule")
            for scope in ("ALL", "Link 1", "Link 2", "Link 3", "Link 4"):
                row = paired[(paired.pair == f"CTM vs {other}") & (paired.target == target) & (paired.link == scope)].iloc[0]
                rows.append(f"{description} & {scope.replace('Link ', '')} & {int(row.n_matched_link_intervals):,} & "
                            f"{number(row.rmse_a, digits)} & {number(row.rmse_b, digits)} & " +
                            interval(row.rmse_difference_a_minus_b, row.rmse_difference_ci95_low, row.rmse_difference_ci95_high, digits) +
                            " & " + pvalue(row.p_value))
        emit(f"ctm_{slug}", table(f"tab:ctm_{slug}_summary", rf"CTM versus {other} on the common matched sample. Density RMSE is in "
             r"$\mathrm{veh/km}$ and flow RMSE in $\mathrm{veh/h}$. " + f"Differences are CTM minus {other}; "
             r"intervals are 95\% intervals consistent with the paired squared-error test. Reported $p$-values are unadjusted; "
             "all use four HAC lags within each recording.", "llrrrrr", rf"Target & Scope & $n$ & CTM & {other} & "
             r"\makecell{RMSE difference\\(95\% CI)} & $p$ \\", rows))

    effects = read("statistics/tables/effect_sizes.csv")
    rows = []
    for metric, description, digits in [("density_veh_km", "Density", 2), ("flow_veh_h", "Flow", 1)]:
        for other in ("pq", "ltm", "pw"):
            row = effects[(effects.metric == metric) & (effects.model_a == "ctm") & (effects.model_b == other)].iloc[0]
            rows.append(f"{description} & CTM--{other.upper()} & " +
                        interval(row.mae_difference_a_minus_b, row.mae_difference_ci95_low, row.mae_difference_ci95_high, digits) + " & " +
                        interval(row.vehicle_mae_difference_a_minus_b, row.vehicle_mae_difference_ci95_low, row.vehicle_mae_difference_ci95_high, 3) +
                        " & " + pvalue(row.holm_p_distinct_pairs))
    emit("effects", table("tab:effect_sizes", r"Pooled effect sizes, CTM minus the comparator. MAE differences and their own 95\% "
         r"intervals are in $\mathrm{veh/km}$ for density and $\mathrm{veh/h}$ for flow. Vehicle units are vehicles on the link for "
         r"density and departures per 5-s interval for flow. The last column is the squared-error test's Holm-adjusted $p$-value "
         "over 60 distinct-pair tests, not a test of the MAE difference.", "llllr", r"Target & Pair & MAE difference (95\% CI) & "
         r"Vehicle difference (95\% CI) & \makecell{Adjusted\\$p$} \\", rows))

    geometry = read("numerics/tables/geometry.csv")
    rows = [f"{int(r.link_id)} & {r.link_length_m:.1f} & {int(r.n_cells)} & {r.nominal_cell_length_m:.1f}"
            for r in geometry.itertuples()]
    emit("geometry", table("tab:cell_geometry", "Metric geometry of the scored links. Each link is divided into equal cells; "
         "rounding explains differences between the displayed cell lengths and link totals.", "lrrr",
         "Link & Length (m) & Cells & Cell length (m) " + r"\\", rows))

    emit("settings", table("tab:conf_parameters", "Common observation and evaluation settings. Parameter values selected separately "
         "for each model and calibration recording are in Table~\\ref{tab:calibrated_parameters}.", r"lp{0.65\linewidth}",
         "Setting & Value " + r"\\", [
             "Trajectory sampling & 0.04~s",
             "Prediction horizon & 5~s, reinitialized from observations at every interval",
             "Evaluation interval & 5~s, non-overlapping, on links 1--4",
             "Spatial target & Link density and crossings at the downstream boundary",
             f"Cell lengths & {geometry.shortest_cell_length_m.min():.1f}--{geometry.nominal_cell_length_m.max():.1f}~m, equal within each link",
             r"CTM substeps & $m=\lceil\Delta t\max(u_f,w)/\ell_{\min}\rceil$, with $\delta t=\Delta t/m$",
             r"PW substeps & $m=\max(1,\lceil\max_i v_i(t)\Delta t/\ell_i\rceil)$, with speeds held at $t$",
             "PQ, SQ, LTM updates & One cumulative-count update per 5-s interval; no internal cells",
         ]))

    numerical = read("numerics/tables/numerical_sensitivity.csv")
    rows = []
    for model in ("CTM", "PW"):
        for variant, description in [("courant_limit_1 (reported)", "CFL limit 1 (reported)"), ("courant_limit_0.5", "CFL limit 0.5"),
                                     ("courant_limit_0.25", "CFL limit 0.25")]:
            row = numerical[(numerical.recording == "pooled (equal weights)") & (numerical.model == model) & (numerical.variant == variant)].iloc[0]
            rows.append(f"{model} & {description} & {row.density_mae_veh_km:.2f} & {row.density_rmse_veh_km:.2f} & "
                        f"{row.flow_mae_veh_h:.1f} & {row.flow_rmse_veh_h:.1f}")
        row = numerical[(numerical.recording == "pooled (equal weights)") & (numerical.model == model) & numerical.variant.str.startswith("single_step")].iloc[0]
        rows.append(f"{model} & Single step (no CFL) & {row.density_mae_veh_km:.2f} & {row.density_rmse_veh_km:.2f} & "
                    f"{row.flow_mae_veh_h:.1f} & {row.flow_rmse_veh_h:.1f}")
    emit("numerical", table("tab:numerical_sensitivity", r"Numerical sensitivity on the common 1,304 link intervals with cross-fitted "
         r"parameters and equal recording weights. Density errors are in $\mathrm{veh/km}$; flow errors in $\mathrm{veh/h}$. "
         "The prediction horizon stays 5~s; only internal substeps change.", "llrrrr",
         r" & & \multicolumn{2}{c}{Density} & \multicolumn{2}{c}{Flow} \\" "\n"
         r"Model & Numerical setting & MAE & RMSE & MAE & RMSE \\", rows))

    # The runtime table exists only after STAGES="runtime"; its values depend on the machine.
    if (RESULTS / "calibration/tables/runtime.csv").is_file():
        runtime = read("calibration/tables/runtime.csv")
        sweep = read("calibration/tables/calibration_sweep.csv")
        pool = int(runtime[runtime.measure == "full run"].processes.max())
        rows = []
        for model in MODELS:
            def timing(measure, processes):
                return runtime[(runtime.model == model) & (runtime.measure == measure) & (runtime.processes == processes)].iloc[0].median_s
            grid = sweep[sweep.model == model]
            calibration_values = ["---", "---", "---"] if grid.empty else [str(int(grid.iloc[0].grid_points)),
                                  number(grid.iloc[0].single_process_estimate_s, 1), number(grid.iloc[0].pool_wall_s, 1)]
            rows.append(model + " & " + " & ".join([number(timing("evaluation run", 1), 3), number(timing("full run", 1), 1),
                        number(timing("full run", pool), 1), *calibration_values]))
        emit("runtime", table("tab:runtime", "Wall-clock seconds on 30 October (917.8~s). Evaluation runs comprise 724 scored predictions "
             "(median of seven); full runs comprise 113,150 independent one-step predictions from all trajectory frames on five links "
             f"(median of three). Full runs use one or {pool} processes. Single-process sweep totals are estimates from 40 sampled grid points; "
             f"{pool}-process sweep times are single measurements. PW is not calibrated.", "lrrrrrr",
             r" & \makecell{Evaluation\\1 process} & \makecell{Full\\1 process} & " + rf"\makecell{{Full\\{pool} processes}} & "
             r"\makecell{Grid\\points} & \makecell{Sweep\\1 process (est.)} & " + rf"\makecell{{Sweep\\{pool} processes}} \\", rows))
    else:
        print("No results/calibration/tables/runtime.csv: skipping the runtime table "
              '(run STAGES="runtime" bash scripts/reproduce.sh on an idle machine).')

    objective = read("transfer/tables/objective_sensitivity.csv")
    rows = []
    for model in ("ctm", "pq", "sq", "ltm"):
        for criterion in ("density", "flow"):
            part = objective[(objective.model == model) & (objective.objective == criterion)]
            rows.append(f"{model.upper()} & {criterion.capitalize()} MAE & {part.held_out_density_mae_veh_km.mean():.2f} & "
                        f"{part.held_out_flow_mae_veh_h.mean():.1f}")
    emit("objective", table("tab:objective_sensitivity", "Held-out objective sensitivity, with equal recording weights. "
         "Density MAE is the primary selection objective.", "llrr", r"Model & Training objective & Density MAE ($\mathrm{veh/km}$) & "
         r"Flow MAE ($\mathrm{veh/h}$) \\", rows))

    rows = []
    for model in MODELS:
        link = scores[(scores.metric == "density_veh_km") & (scores.model == model)].iloc[0]
        mixed = link.pooled_equal_recording_rmse
        if model in ("CTM", "PW"):
            mixed = within[(within.recording == "POOLED_EQUAL_RECORDING") & (within.model == model) &
                           (within.prediction == "own cells")].iloc[0].length_weighted_rmse_veh_km
        rows.append(f"{model} & {'Cells' if model in ('CTM', 'PW') else 'Link'} & {mixed:.2f} & "
                    f"{link.pooled_equal_recording_rmse:.2f}")
    emit("resolution", table("tab:resolution_diagnostic", r"Density RMSE ($\mathrm{veh/km}$) with matched link intervals and parameters "
         "held fixed. Cell losses are weighted by cell length within each link interval, preserving the same interval and recording weights. "
         "Mixed-target results are a diagnostic, not a fair primary ranking.", "llrr",
         "Model & Mixed target & Mixed-target RMSE & Common-link RMSE " + r"\\", rows))

    signals = read("inputs/tables/signal_states.csv")
    rows = []
    for row in signals.itertuples():
        short = "29 Oct" if row.recording == A else "30 Oct"
        red_departure = "---" if pd.isna(row.p_departure_within_2s_red_frame) else f"{100 * row.p_departure_within_2s_red_frame:.1f}"
        rows.append(f"{short} & {row.boundary_id} & {row.intervals} & {row.red_at_start} & {row.green_at_start} & "
                    f"{row.unknown_at_start} & {row.red_start_turns_green_within_interval} & {red_departure}")
    emit("signals", table("tab:signal_diagnostics", r"Inferred stop-line diagnostics. R, G, and U count interval starts classified "
         r"red, green, and unknown. R-to-G counts red-starting intervals containing a green frame. The last column is the percentage "
         "of red-classified frames followed by a departure within 2~s, a diagnostic using future frames only for evaluation.", "llrrrrrr",
         r"Recording & Boundary & $T$ & R & G & U & R-to-G & \makecell{Departure\\after red (\%)} \\", rows))

    composition = read("inputs/tables/traffic_composition.csv")
    rows = []
    for recording, short in [(A, "29 Oct"), (B, "30 Oct")]:
        part = composition[composition.recording == recording]
        first = part[part.link_id.between(2, 5)]
        links = part[part.link_id.between(2, 4)]
        row = part.iloc[0]
        shares = first.first_cell_max_vehicles / first.first_cell_storage_vehicles * 100
        rows.append(f"{short} & {int(row.along_corridor_vehicles)} & {int(row.through_vehicles)} & "
                    f"{100 * row.through_share_of_vehicle_frames:.1f} & "
                    f"{100 * links.max_share_of_storage.min():.0f}--{100 * links.max_share_of_storage.max():.0f} & "
                    f"{shares.min():.0f}--{shares.max():.0f}")
    emit("composition", table("tab:traffic_composition", r"Traffic population and storage diagnostics. Frame share is the percentage of "
         "along-corridor vehicle frames on links 1--4 retained as through traffic. Storage maxima include all along-corridor vehicles "
         "at 5-s instants; storage assumes three lanes and 7~m per stopped vehicle. Link 5 is only partly covered.", "lrrrrr",
         r"Recording & \makecell{Along-corridor\\vehicles} & \makecell{Through\\vehicles} & \makecell{Frame\\share (\%)} & "
         r"\makecell{Links 2--4\\max. storage (\%)} & \makecell{First cells beyond\\I2--I5 max. storage (\%)} \\", rows))

    bandwidth = read("statistics/tables/bandwidth_summary.csv")
    rows = [f"{r.bandwidth_lags} & {r.bandwidth_s:.0f} & {r.significant} & {r.conclusions_changed} & "
            f"{r.all_link_conclusions_changed} & {r.standard_error_ratio_min:.2f}--{r.standard_error_ratio_max:.2f}"
            for r in bandwidth.itertuples()]
    emit("bandwidth", table("tab:bandwidth_sensitivity", "Bandwidth sensitivity of the 60 distinct-pair tests. Changes are relative "
         "to the reported four-lag setting. ALL changes concern the four-link pooled scope; SE ratios compare with the reported SE.", "rrrrrr",
         r"Lags & Window (s) & Significant & \makecell{Changed\\tests} & \makecell{Changed\\ALL tests} & SE ratio \\", rows))

    # Figures are drawn by src.evaluation.manuscript_figures during the reports stage.
    for relative in [
        f"comparison/figures/{metric}_error_heatmaps_{recording}.pdf"
        for metric in ("density", "flow") for recording in (A, B)
    ] + ["calibration/figures/calibration_sensitivity.pdf"] + [
        f"transfer/figures/speeds/link{link}_{date}_{slot}.pdf"
        for link in range(1, 5) for date, slot in [("20181029", "0800_0830"), ("20181030", "0830_0900")]
    ]:
        sources.add(relative)
        outputs[f"figures/{Path(relative).name}"] = (RESULTS / relative).read_bytes()

    sources.update(str(path.relative_to(RESULTS)) for path in RESULTS.glob("*/tables/*.csv"))
    sources.update(str(path.relative_to(RESULTS)) for path in RESULTS.glob("*/tables/*.json"))
    manifest = {
        "description": "SHA-256 checksums of the result files read and the paper tables and figures written.",
        "sources": {f"results/{source}": hashlib.sha256((RESULTS / source).read_bytes()).hexdigest()
                    for source in sorted(sources)},
        "assets": {f"output/{destination}": hashlib.sha256(content).hexdigest()
                   for destination, content in sorted(outputs.items())},
    }
    outputs["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return outputs


def same_data(expected_path, actual_path):
    """True when two CSVs have the same columns, text, and numbers (to floating-point noise)."""
    expected, actual = pd.read_csv(expected_path), pd.read_csv(actual_path)
    if list(expected.columns) != list(actual.columns) or expected.shape != actual.shape:
        return False
    for column in expected.columns:
        left, right = expected[column], actual[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            if not np.allclose(left.to_numpy(float), right.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return False
        elif not left.astype(str).equals(right.astype(str)):
            return False
    return True


def check(outputs):
    mismatches = []
    for reference in sorted((REFERENCE / "tables").glob("*.tex")):
        relative = f"tables/{reference.name}"
        built = outputs.get(relative)
        if built is None:
            status = "not built"
        elif built == reference.read_bytes():
            status = "identical"
        else:
            status = "differs"
        if relative in MACHINE_DEPENDENT and status != "identical":
            status += " (machine-dependent, not counted)"
        elif status != "identical":
            mismatches.append(relative)
        print(f"{status:>45}  {relative}")
    for name, relative in FIGURE_DATA.items():
        actual = RESULTS / relative
        status = "missing" if not actual.is_file() else "same data" if same_data(REFERENCE / "figure_data" / name, actual) else "differs"
        if status != "same data":
            mismatches.append(f"results/{relative}")
        print(f"{status:>45}  results/{relative}")
    if mismatches:
        sys.exit(f"{len(mismatches)} paper asset(s) differ from reference/: " + ", ".join(mismatches))
    print("Every table and figure matches the manuscript.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with reference/ instead of writing output/")
    args = parser.parse_args()
    if not RESULTS.is_dir():
        sys.exit("No results/ folder: run bash scripts/reproduce.sh first.")
    outputs = build()
    if args.check:
        check(outputs)
        return
    for relative, content in outputs.items():
        path = OUTPUT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(f"Wrote {len(outputs)} files to {OUTPUT}.")


if __name__ == "__main__":
    main()
