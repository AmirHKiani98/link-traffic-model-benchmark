# Matched five model evaluation

## Primary comparison (one sample for every headline ranking)

`scripts/reproduce.sh` runs the whole pipeline below for every design
(preprocessing, calibration, the cross-fitted, in-sample, fixed, and external
designs, the evaluations, and the report tables and figures under `results/`),
and `scripts/build_paper_assets.py` turns those CSVs into the paper's LaTeX
tables under `output/`. The commands here are the individual steps.

Every score table, ranking, paired test, and heatmap comes from one file:
`matched_evaluation.csv`. A row enters it only if the observation and all five
model predictions exist for that recording, link, interval, and boundary.

```bash
A=d1_20181029_0800_0830; B_REC=d1_20181030_0830_0900
C=.cache/evaluation/protocol/calibration
B=.cache/evaluation/protocol/cross_calibrated   # one folder per design
for r in $A $B_REC; do python -m src.evaluation.grid_calibration calibrate $r --output-dir $C; done
python -m src.evaluation.grid_calibration export $A $B_REC --calibration-dir $C --scheme cross \
    --output-dir $B/export              # runs every model with its selected parameters, then exports
# For a fixed parameter set instead: python -m src.evaluation.export_matched <rec> --parameter-hash <hash> --output-dir $B/export
python -m src.evaluation.matched $B/export/manifest.json $B/matched
python -m src.evaluation.manuscript_stats $B/matched/matched_evaluation.csv $B/paired_tests.csv
python -m src.evaluation.manuscript_tables --export-dir $B/export --matched-dir $B/matched \
    --paired-tests $B/paired_tests.csv --output-dir $B/tables
python -m src.evaluation.manuscript_figures heatmaps $B/matched/matched_evaluation.csv \
    --recording d1_20181030_0830_0900 --label "Oct 30, 08:30–09:00" --output-dir $B/figures
```

* **Observations** (`export_matched`) are read from the preprocessing files,
  never from a model result. Occupancy is the number of vehicles on the link
  at the interval end (`<recording>_density_entry_exit_<geo>.csv`); the
  boundary count is the number of vehicles that leave the link during
  `[start, end)`, counted from link membership in consecutive frames
  (`<recording>_link_boundary_counts_link_boundary_v1_<geo>.csv`), so a
  vehicle that leaves from any cell is counted. The exporter fails if the two
  files cover different frames or disagree on occupancy, and if any model
  result echoes different values, so the provenance is checked on every run.
* **Boundary IDs** name the corridor intersection at which each link ends
  (`I2`–`I5` for links 1–4, rows of `traffic_lights.csv`); `boundaries.csv`
  records the coordinates and the link-end offset.
* **Intervals** are non-overlapping: starts lie on `origin + k * step`
  (default `0 + 5k` s on the recording clock), and `step` must equal the model
  time step. `matched.py` rejects overlapping observation intervals.
* **Predictions**: CTM and PW cell vehicles are summed and divided by the full
  link length; PQ, SQ, and LTM provide one cell spanning the link. Every
  model's downstream rate is converted back to a count at the same boundary.
  Cell-level errors are written separately (`cell_analysis.csv`,
  `cell_scores.csv`) and never enter the link ranking.
* **Weights**: `pooled_equal_recording` (primary) gives each recording equal
  weight; `pooled_row_weighted` weights each matched row equally and is the
  sensitivity check. `weights.csv` lists both for every recording and link;
  `coverage.csv` and `coverage_by_link.csv` list exclusions.
* **Paired tests** (`manuscript_stats`) use the same rows. The ALL scope
  averages link loss differentials at the same interval; Newey–West lags count
  intervals (default `floor(4 (T/100)^(2/9))`, four lags for T = 145–181);
  recordings are pooled without cross-recording covariance. Each row also
  gives the RMSE difference with the test's interval in RMSE units (the MSE
  interval divided by `RMSE_A + RMSE_B`, so it excludes zero exactly when
  p < 0.05), the relative RMSE difference, and the MAE difference with its own
  interval and p-value. `manuscript_tables` adds Holm-adjusted p-values over
  the tests of Tables 3–5.
* **Calibration sensitivity figure** (`manuscript_figures sensitivity`) draws
  the density MAE along one-parameter slices of each calibration grid through
  the selected point, in veh/km, and writes the plotted values to
  `calibration_sensitivity.csv`:
  `python -m src.evaluation.manuscript_figures sensitivity $P/calibration --recordings A B --labels "..." "..." --link-scores <link_scores.csv> --output-dir <dir>`.
* **Speed distributions** (`manuscript_figures speeds`) draws Figures 3–4 from
  the through-traffic caches (`*_fully_process_vehicles_*.csv`): every 0.04-s
  frame of a through vehicle on links 1–4, as shares of the link's frames in
  2-km/h bins, with the mean over all frames. It writes one PDF per recording
  and link (`speeds/link{n}_{tag}.pdf`), previews of Figure 3 (links 1–2) and
  Figure 4 (links 3–4) for the first two recordings, and per-link statistics:
  `python -m src.evaluation.manuscript_figures speeds <file> <file> [<file>] --labels "..." "..." --tags <tag> <tag> --output-dir <dir> --summary <csv>`.
* **Runtime** (`runtime`) times, on one recording, the task preparation, one
  evaluation run (the scored one-step predictions), one full run (every
  0.04-s frame on every link) with one process and with a process pool, and
  the calibration sweep (single-process cost estimated from sampled grid
  points; pool wall time measured). Result files are not written during the
  timings. Set `OMP_NUM_THREADS=1` (and the OpenBLAS/MKL equivalents) so that
  one process uses one core.
* **Robustness of the paired tests** (`paired_sensitivity`) writes effect sizes
  for every distinct pair (also in vehicles), the tests under bandwidths of
  0–24 lags, dependence diagnostics (autocorrelation, correlation between
  links, and the standard errors that ignore them), a moving-block bootstrap,
  and Holm adjustments:
  `python -m src.evaluation.paired_sensitivity $B/matched/matched_evaluation.csv --output-dir <dir>`.
* **Revision summaries** (`revision_tables`): Table C (`calibration-summary`),
  CTM cell errors by position (`cell-positions`), the legacy pooled scores
  (`legacy-pooled`), the identity between a model's count and departure errors
  (`error-identity`, Table I), stops of through vehicles at the stop lines
  (`stops`), and the effect of each correction (`correction-ladder
  "LABEL=DESIGN_DIR" ...`, Table L), which reads each step's
  `matched/matched_evaluation.csv` and reports MAE in veh/km or veh/h and in
  vehicles, the change from the previous step, and the rows whose prediction or
  observation changed.
* **Calibration** (`grid_calibration calibrate`) searches a grid of free-flow
  speed, wave speed, jam density, and capacity (link totals for three lanes)
  for each of CTM, PQ, SQ, and LTM, over only the parameters the model uses.
  The objective is link density MAE on links 1–4 and the same non-overlapping
  intervals; flow MAE is recorded for every grid point. Because every
  prediction is an independent one-step calculation, only the tasks on the
  evaluation grid are run, with the parameter-dependent task fields rebuilt by
  the data loader's own expressions. `grid_calibration verify` checks that
  these predictions equal a cached full run; `grid_calibration verify-designs`
  does so for every parameter set the designs export (40 checks, written to
  `verify_grid_vs_full.csv`; it fails if any prediction differs). Points within `1e-9` of the best
  score are ties. Ties occur in jam density and wave speed above a threshold,
  where the supply constraint never binds on the training recording; the least
  restrictive (largest) tied values are selected (the selection fails if no
  tied point has the largest value of every parameter), `calibration.json` reports
  each parameter's tied range, and the cross export records the held-out score
  range over all tied points (`parameters.json`, `tie_sensitivity`). PW is not calibrated: its scored density and flow use
  the observed speeds at `t` and do not depend on these four parameters.
  The `cross` export scheme scores each recording with the parameters selected
  on the other; `in-sample` uses the same recording; `external --source REC`
  scores recordings that were never calibrated with the parameters selected on
  `REC`. `TrafficModel.run_calibration` is the older full-run sweep with the
  same objective.
* **Within-link analysis** (`tables/within_link.csv`) scores every model on
  the same observed cells: CTM and PW with their own cells, every model with its
  link total spread uniformly, and the observed link total spread uniformly
  (the best a link-level model can do). Length-weighted errors weight each cell
  by its share of the link; per-cell errors weight cells equally.
* `design_summary` puts the pooled scores of several design folders in one
  table, to show how each design choice changes the ranking.
* **Persistence baseline** (`baselines`) scores, on the same rows, a prediction
  that uses only observations at or before `t`: link vehicles at `t + dt` equal
  those at `t`, and departures equal those during `[t - dt, t)`. It writes the
  model scores with `skill = 1 - MAE / persistence MAE`.
* **Stop-line states** (`signal_states`) count red, green, and unknown states
  at the interval starts, how often the state changes within an interval, and,
  over all frames, how often a vehicle crosses the stop line within 2 s of a
  red or green frame (a check on the inference).
* **Traffic composition** (`traffic_composition`) reports the through-traffic
  share of the corridor vehicles and, counting all along-corridor vehicles, the
  most vehicles each link and its first cell held at a 5-s instant, against
  their storage. It reads the preprocessing caches only.
* **Time steps** (`time_step`) reports the cell geometry, CTM's internal
  substeps and Courant numbers over the whole grid, the link travel times that
  keep PQ, SQ, and LTM causal, PW's Courant numbers for a single 5-s step, and
  the errors of CTM and PW on the matched rows for Courant limits 1, 0.5, and
  0.25 and for one unsubstepped step (`numerical_sensitivity.csv`). It scores
  the matched rows directly through `GridProblem`, without full model runs.
* **Transfer** (`transfer`) builds three tables: every recording's length,
  vehicle counts, scored span, mean observed flow and density, and role
  (`sample_roles.csv`); held-out, in-sample, external, and persistence scores
  by scored and calibration recording (`transfer.csv`); and the training and
  held-out scores of the density-optimal and flow-optimal grid points
  (`objective_sensitivity.csv`, from the grid files only).

```bash
python -m src.evaluation.baselines $B/matched/matched_evaluation.csv $B/tables/link_scores.csv \
    --output $B/tables/persistence_scores.csv
python -m src.evaluation.signal_states $B/matched/matched_evaluation.csv --output $B/tables/signal_states.csv
python -m src.evaluation.traffic_composition $A $B_REC --output $B/tables/traffic_composition.csv
# External recording X, scored with each calibration, then the transfer tables
python -m src.evaluation.grid_calibration export X --calibration-dir $C --scheme external --source $A --output-dir $E1/export
python -m src.evaluation.matched $E1/export/manifest.json $E1/matched   # likewise $E2 with --source $B_REC
python -m src.evaluation.transfer --protocol-dir <protocol> --recordings $A $B_REC --external X \
    --external-run $A=$E1 --external-run $B_REC=$E2 --output-dir <tables>
```

The current preprocessing keeps only vehicles observed on all five corridor
links and drops vehicles present in the first frame, so the targets are
through-corridor traffic and side-road entries and exits are excluded from
both the model inputs and the observations. Points before the first
intersection and past the last one are dropped first, so vehicles waiting at
the first intersection are not on link 1. `grid_calibration preprocess REC...`
builds these files for each recording (geometry hash `587a4b8b`); the
calibration and export commands take `--signal-rule radius` to rebuild every
input under the earlier signal rule, in a separate cache.

## Input format for `matched.py`

Run `python3 -m src.evaluation.matched manifest.json output_dir` after preparing
one standardized observation CSV and five standardized prediction CSVs per
recording (`export_matched` writes them). Paths in the manifest are relative to
the manifest file.

```json
{
  "recordings": [
    {
      "id": "20181029_0800_0830",
      "observations": "observations_29.csv",
      "models": {
        "ctm": "ctm_29.csv", "pq": "pq_29.csv", "sq": "sq_29.csv",
        "ltm": "ltm_29.csv", "pw": "pw_29.csv"
      }
    }
  ]
}
```

Each observation row has these columns:

`recording,link_id,interval_start_s,interval_end_s,boundary_id,link_length_m,observed_link_vehicles,observed_boundary_count`

Each prediction row has these columns:

`recording,link_id,interval_start_s,interval_end_s,boundary_id,cell_id,cell_length_m,predicted_cell_vehicles,predicted_boundary_count`

`observed_cell_vehicles` is an optional prediction-file column for a separate
cell analysis. Supply it for every cell in a link row or leave it blank for
every cell. Its sum must equal `observed_link_vehicles`.

Intervals are half-open `[start, end)` in seconds from the start of the named
recording. `boundary_id` identifies the **same physical counting cross-section**
for every model and the observation. Use `downstream` for the link exit when
comparing existing link outflow models. Counts are vehicles crossing that
cross-section **during that interval**; they are not veh/h rates. Supply the
boundary count on exactly one cell row for each model and leave it blank on the
other cells. Point models use one cell spanning the link. For every model, the
cell lengths must sum to the full link length. Observed and predicted vehicle
numbers must both describe occupancy at `interval_end_s`. Link
density is `sum(predicted_cell_vehicles) / (link_length_m / 1000)` in veh/km.
Flow is `predicted_boundary_count * 3600 / interval_duration_s` in veh/h.

The evaluator rejects duplicate keys, incomplete boundary counts, inconsistent
cell geometry, nonfinite or negative measurements, and link/cell length or
observed occupancy mismatches, and overlapping observation intervals. It scores
only the intersection of keys present in the observations and **all five**
model files. `matched_evaluation.csv` has one row per common key with both
`row_weight` (`1 / N`) and `equal_recording_weight` (`1 / (R n_r)`).
`scores.csv` has MAE/RMSE for each recording, each recording and link, and
both pooled weightings overall and by link; `weights.csv` reports the matched
row count and both weight fractions for each recording and link;
`coverage.csv` and `coverage_by_link.csv` report excluded rows.
The separately written `cell_analysis.csv` and `cell_scores.csv` do not affect
the five model link ranking. Cell comparisons use each model's own partition.
The exporter must verify that its cells are contiguous and that a shared
`boundary_id` refers to the same surveyed cross-section in every input; length
sums and an identifier alone cannot establish those geometric facts.

The old LTM local-derivative function returns `k` at a cell position and `q`
over an epsilon interval; those outputs cannot be used as link counts. The
current CLI prepares link-transmission tasks from the upstream/downstream
cumulative curves and emits one-step link occupancy and downstream interval
flow, which can enter the common comparison.

## Legacy diagnostics (not the primary comparison)

`cache_report`, `paired_hac`, `corridor_audit`, and `plot_results` predate the
protocol above. They read observations echoed in the CTM result, match on link
and start time only, and score overlapping 5 s windows that start every
0.04 s. Keep them for diagnosis only. Run the model CLI for CTM, PQ, SQ, LTM,
and PW on the same recording and parameters, then:

```bash
python3 -m src.evaluation.cache_report d1_20181029_0800_0830 --cache-dir .cache --output-dir .cache/evaluation/20181029
python3 -m src.evaluation.paired_hac .cache/evaluation/20181029/matched_five_models.csv .cache/evaluation/20181029/paired_hac.csv --bandwidth 125
python3 -m src.evaluation.corridor_audit d1_20181029_0800_0830 .cache/evaluation/20181029/matched_five_models.csv .cache/evaluation/20181029 --cache-dir .cache
```

After generating the three per-recording reports, run
`python3 -m src.evaluation.plot_results` to create PNG and PDF figures under
`.cache/evaluation/figures/`. The grouped MAE chart reads each `scores.csv`;
the CTM–PW interval chart reads each `paired_hac.csv`. Both retain the distinct
density and flow sample counts.

`cache_report` rejects mismatched observations, geometry, invalid predictions,
and duplicate link/time rows. Its link density uses vehicles divided by the
same link length for every model; flow is the last cell's downstream rate over
the five-second interval. `scores.csv` reports MAE and RMSE with units in the
metric name and a matched sample count for each metric. The matched file retains the
recording, link, interval, observed values, and each model's predictions.
The terminal link has no signalized downstream boundary, and the revision runs
`cache_report` on links 1–4 only (`--links 1 2 3 4`, with `--geo-hash` to
select the current geometry). If the terminal link is included and has no
recorded exit, `cache_report` marks its downstream flow unobserved,
leaves the observed flow field blank, and excludes it from flow scores and
paired flow tests. It remains in density scores. The flow and density sample
counts therefore differ, and `coverage.json` records the excluded link.
If calibration has created several caches for one recording, pass
`--parameter-hash` with the final hash component of the desired result filename.

The five-second model windows start every 0.04 seconds and overlap strongly.
`paired_hac` averages paired absolute-error differences over the same links at
each timestamp, then uses a Bartlett Newey-West variance with the stated lag
bandwidth. A bandwidth of 125 trajectory samples covers five seconds. These
intervals describe one recording; they do not replace independent-period
validation. The signal phase is inferred from observed movement, so these
comparisons are retrospective one-step calculations, not deployment forecasts.
The HAC tool requires uninterrupted 0.04-second timestamps. The corridor audit
reports overlap among vehicle exclusion categories and identifies link windows
whose change in occupancy is not explained by upstream entry minus downstream
exit. It writes separate scores for windows without such residuals; its
minor-road count reflects an unvalidated slope heuristic.
