#!/usr/bin/env bash
# Regenerate every result, table, and figure from the raw pNEUMA recordings.
#
# Run from the repository root with the project environment:
#     bash scripts/reproduce.sh                      # everything except the runtime benchmark
#     STAGES="runtime" bash scripts/reproduce.sh     # wall-clock benchmark, alone on an idle machine
#     STAGES="paper" bash scripts/reproduce.sh       # only rebuild output/ from results/
#
# STAGES selects stages (default: all but runtime), always run in this order:
#   preprocess  download the three recordings (area d1) and build the corridor files
#   calibrate   grid calibration of CTM, PQ, SQ, LTM on 29 and 30 October
#   designs     cross-fitted (primary), in-sample, two fixed parameter sets, dt = 1 s,
#               and the external recording (24 October) under each calibration
#   evaluate    matched rows, paired tests, and score tables of every design; check that
#               grid predictions equal the exported full runs (verify-designs)
#   reports     result tables (CSV) and figures (PDF, PNG) under results/
#   runtime     wall-clock benchmark; run alone on an otherwise idle machine
#   paper       LaTeX tables and figures of the paper under output/ (also runs after
#               reports or runtime)
#
# Environment variables: PY (Python interpreter), WORKERS (process pool size).
# Preprocessed files and model results are cached under .cache/ and reused only
# when their inputs (geometry, parameters, boundary counts, task layout, signal
# rule) are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
if [[ -z ${PY:-} ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi
STAGES=${STAGES:-"preprocess calibrate designs evaluate reports paper"}
WORKERS=${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}

A=d1_20181029_0800_0830
B=d1_20181030_0830_0900
C=d1_20181024_0830_0900
P=.cache/evaluation/protocol
D=results

has() { [[ " $STAGES " == *" $1 "* ]]; }
log() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }
geo_hash() { $PY -c "from src.evaluation.export_matched import GEO_HASH; print(GEO_HASH)"; }

evaluate_design() {  # $1 = design folder with export/
  $PY -m src.evaluation.matched "$1/export/manifest.json" "$1/matched"
  $PY -m src.evaluation.manuscript_stats "$1/matched/matched_evaluation.csv" "$1/paired_tests.csv"
  $PY -m src.evaluation.manuscript_tables --export-dir "$1/export" --matched-dir "$1/matched" \
      --paired-tests "$1/paired_tests.csv" --output-dir "$1/tables"
}

if has preprocess; then
  log "preprocess $A $B $C"
  $PY -m src.evaluation.grid_calibration preprocess $A $B $C
fi

if has calibrate; then
  for r in $A $B; do
    log "calibrate $r"
    $PY -m src.evaluation.grid_calibration calibrate $r --output-dir $P/calibration --workers $WORKERS
  done
fi

if has designs; then
  log "cross-fitted design (primary)"
  $PY -m src.evaluation.grid_calibration export $A $B --calibration-dir $P/calibration --scheme cross \
      --output-dir $P/cross_calibrated/export --workers $WORKERS
  log "in-sample design"
  $PY -m src.evaluation.grid_calibration export $A $B --calibration-dir $P/calibration --scheme in-sample \
      --output-dir $P/in_sample_calibrated/export --workers $WORKERS
  log "fixed baseline"
  $PY -m src.evaluation.grid_calibration export $A $B --scheme fixed --uf 15 --w 10 --kj 180 --q 3000 \
      --output-dir $P/baseline/export --workers $WORKERS
  log "fixed 30/10/360/6000"
  $PY -m src.evaluation.grid_calibration export $A $B --scheme fixed --uf 30 --w 10 --kj 360 --q 6000 \
      --output-dir $P/table2/export --workers $WORKERS
  log "fixed baseline, dt = 1 s"
  $PY -m src.evaluation.grid_calibration export $A $B --scheme fixed --uf 15 --w 10 --kj 180 --q 3000 --dt 1 \
      --output-dir $P/baseline_dt1/export --workers $WORKERS
  for S in $A $B; do
    log "external: 24 October with parameters from $S"
    $PY -m src.evaluation.grid_calibration export $C --calibration-dir $P/calibration --scheme external \
        --source $S --output-dir $P/external_oct24/from_${S:3:8}/export --workers $WORKERS
  done
fi

if has evaluate; then
  for design in cross_calibrated in_sample_calibrated baseline table2 baseline_dt1 \
                external_oct24/from_20181029 external_oct24/from_20181030; do
    log "evaluate $design"
    evaluate_design $P/$design
  done
  # The design labels below are written into design_summary.csv.
  $PY -m src.evaluation.design_summary \
      "fixed baseline (15/10/180/3000)=$P/baseline" \
      "fixed Table 2 (30/10/360/6000)=$P/table2" \
      "fixed baseline, dt = 1 s=$P/baseline_dt1" \
      "calibrated in-sample=$P/in_sample_calibrated" \
      "calibrated cross (primary)=$P/cross_calibrated" \
      --output $P/design_summary.csv
  log "verify: grid predictions equal the exported full runs"
  $PY -m src.evaluation.grid_calibration verify-designs $A $B --external $C \
      --calibration-dir $P/calibration --output $P/verify_grid_vs_full.csv
fi

if has reports; then
  X=$P/cross_calibrated
  GEO=$(geo_hash)

  log "comparison: scores, paired tests, error heatmaps"
  mkdir -p $D/comparison/tables $D/comparison/figures
  for f in link_scores link_scores_by_link model_runtimes_and_settings paired_tests_tables_3_5 rankings \
           sample_coverage within_link; do
    cp $X/tables/$f.csv $D/comparison/tables/$f.csv
  done
  cp $X/paired_tests.csv $D/comparison/tables/paired_tests_all_pairs.csv
  cp $P/in_sample_calibrated/tables/link_scores.csv $D/comparison/tables/link_scores_in_sample_calibration.csv
  cp $X/matched/weights.csv $D/comparison/tables/weights.csv
  cp $X/matched/coverage_by_link.csv $D/comparison/tables/coverage_by_link.csv
  cp $P/design_summary.csv $D/comparison/tables/design_summary.csv
  $PY -m src.evaluation.revision_tables calibration-summary --calibration-dir $P/calibration --cross-dir $X \
      --output $D/comparison/tables/calibration_summary.csv
  $PY -m src.evaluation.revision_tables cell-positions $X/matched/cell_analysis.csv \
      --output $D/comparison/tables/cell_position_errors.csv
  $PY -m src.evaluation.revision_tables error-identity $X/matched/matched_evaluation.csv \
      --output $D/comparison/tables/error_identity.csv
  $PY -m src.evaluation.manuscript_figures heatmaps $X/matched/matched_evaluation.csv \
      --recording $A --label "29 Oct 2018, 08:00–08:30" --output-dir $D/comparison/figures
  $PY -m src.evaluation.manuscript_figures heatmaps $X/matched/matched_evaluation.csv \
      --recording $B --label "30 Oct 2018, 08:30–09:00" --output-dir $D/comparison/figures

  log "inputs: persistence benchmark, signal states, traffic composition, stops"
  mkdir -p $D/inputs/tables
  $PY -m src.evaluation.baselines $X/matched/matched_evaluation.csv $X/tables/link_scores.csv \
      --output $D/inputs/tables/persistence_scores.csv
  $PY -m src.evaluation.signal_states $X/matched/matched_evaluation.csv --output $D/inputs/tables/signal_states.csv
  $PY -m src.evaluation.traffic_composition $A $B --output $D/inputs/tables/traffic_composition.csv
  $PY -m src.evaluation.revision_tables stops .cache/${A}_fully_process_vehicles_$GEO.csv \
      .cache/${B}_fully_process_vehicles_$GEO.csv .cache/${C}_fully_process_vehicles_$GEO.csv \
      --output $D/inputs/tables/stops_at_stop_lines.csv

  log "transfer: calibration transfer, external recording, speed distributions"
  mkdir -p $D/transfer/tables $D/transfer/figures
  cp $P/external_oct24/from_20181029/paired_tests.csv $D/transfer/tables/paired_tests_oct24_from_oct29.csv
  cp $P/external_oct24/from_20181030/paired_tests.csv $D/transfer/tables/paired_tests_oct24_from_oct30.csv
  $PY -m src.evaluation.transfer --protocol-dir $P --recordings $A $B --external $C \
      --external-run $A=$P/external_oct24/from_20181029 \
      --external-run $B=$P/external_oct24/from_20181030 \
      --output-dir $D/transfer/tables
  $PY -m src.evaluation.manuscript_figures speeds \
      .cache/${A}_fully_process_vehicles_$GEO.csv .cache/${B}_fully_process_vehicles_$GEO.csv \
      .cache/${C}_fully_process_vehicles_$GEO.csv \
      --labels "29 Oct 2018, 08:00–08:30" "30 Oct 2018, 08:30–09:00" "24 Oct 2018, 08:30–09:00" \
      --tags 20181029_0800_0830 20181030_0830_0900 20181024_0830_0900 \
      --output-dir $D/transfer/figures --summary $D/transfer/tables/speed_distributions.csv

  log "numerics: geometry, time step, CFL substeps"
  mkdir -p $D/numerics/tables
  $PY -m src.evaluation.time_step --calibration-dir $P/calibration --recordings $A $B --external $C \
      --output-dir $D/numerics/tables

  log "statistics: test robustness, effect sizes, Holm adjustment"
  mkdir -p $D/statistics/tables
  $PY -m src.evaluation.paired_sensitivity $X/matched/matched_evaluation.csv --output-dir $D/statistics/tables

  log "calibration: sensitivity figure"
  mkdir -p $D/calibration/tables $D/calibration/figures
  $PY -m src.evaluation.manuscript_figures sensitivity $P/calibration --recordings $A $B \
      --labels "Calibrated on 29 Oct" "Calibrated on 30 Oct" \
      --link-scores $D/comparison/tables/link_scores.csv --output-dir $D/calibration/figures
  mv $D/calibration/figures/calibration_sensitivity.csv $D/calibration/tables/
fi

if has runtime; then
  log "runtime benchmark with $WORKERS processes (needs an idle machine)"
  mkdir -p $D/calibration/tables
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  $PY -m src.evaluation.runtime --recording $B --parameters $P/cross_calibrated/export/parameters.json \
      --output-dir $D/calibration/tables --processes $WORKERS --repeats 3 --sample-points 40
fi

if has reports || has runtime || has paper; then
  log "paper tables and figures"
  $PY scripts/build_paper_assets.py
fi
log "done: $STAGES"
