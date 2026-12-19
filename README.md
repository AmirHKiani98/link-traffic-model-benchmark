# Link-based traffic flow model benchmark

Code, run script, and table and figure builders for the paper *A Case-Study
Benchmark of Link-Based Traffic Flow Models Using High-Resolution Urban
Trajectory Data*. Five link models are scored against drone trajectories
from the pNEUMA dataset on a signalized corridor in Athens:

| Model | Module |
|---|---|
| Point Queue (PQ) | `src/model/point_queue.py` |
| Spatial Queue (SQ) | `src/model/spatial_queue.py` |
| Cell Transmission Model (CTM) | `src/model/ctm.py` |
| Link Transmission Model (LTM) | `src/model/ltm.py` |
| Payne–Whitham (PW) | `src/model/pw.py` |

One command runs the whole pipeline from the raw recordings to the paper's
tables and figures. A second command checks the result against the
manuscript. Release `v1.0.0` is the version that produced the manuscript's
results, and those results are included in `results/`.

## What is measured

Every scored value is a one-step prediction over 5 s. For each of links 1–4
and each non-overlapping 5-s interval `[t, t + 5 s)`, a model starts from the
observed state at `t` and predicts the number of vehicles on the link at
`t + 5 s` and the number that leave the link during the interval. The next
interval starts again from observations.

The models receive the vehicles entering the link during the interval and the
stop-line state inferred from vehicle speeds. PW also receives the observed
cell speeds at `t`. Only through traffic is modelled: vehicles observed on all
five corridor links. A persistence benchmark uses only observations at or
before `t`.

Three morning recordings of area d1 are used:

| Recording | Role |
|---|---|
| 29 Oct 2018, 08:00–08:30 | Calibration and held-out evaluation |
| 30 Oct 2018, 08:30–09:00 | Calibration and held-out evaluation |
| 24 Oct 2018, 08:30–09:00 | External evaluation only |

CTM, PQ, SQ, and LTM are calibrated by grid search on one of the first two
recordings and scored on the other, in both directions (the primary,
cross-fitted design). PW is not calibrated. The full protocol is in
[`src/evaluation/README.md`](src/evaluation/README.md) and
[`src/model/README.md`](src/model/README.md).

## Requirements

- Python 3.14. The pinned versions in `requirements.txt` are the ones that
  produced the manuscript's results (Python 3.14.4 on Linux).
- Internet access on the first run. The three recordings (about 265 MB) are
  downloaded from Zenodo.
- Disk space for `.cache/`. Allow at least 10 GB; the preprocessed corridor
  files alone take about 7 GB.
- Several CPU cores. Calibration runs in a process pool.

## Install

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests        # optional: 128 unit tests, no data needed
```

## Reproduce the paper

```bash
bash scripts/reproduce.sh                                  # raw data -> results/ -> output/
.venv/bin/python scripts/build_paper_assets.py --check     # compare with the manuscript
```

`reproduce.sh` uses `.venv/bin/python` if it exists, otherwise `python3`.
Set `PY` to choose another interpreter and `WORKERS` to set the pool size
(default: all cores). The manuscript's results used `WORKERS=28` on a 32-thread
machine. There, calibration through evaluation took about 22 minutes and the
reports about 2 minutes, after preprocessing.

The runtime table is a wall-clock benchmark. Run it separately on an
otherwise idle machine; it took about 15 minutes there:

```bash
STAGES="runtime" WORKERS=28 bash scripts/reproduce.sh
```

### Stages

Set `STAGES` to run a subset. Stages always run in this order:

| Stage | What it does |
|---|---|
| `preprocess` | Downloads the three recordings and builds the corridor files |
| `calibrate` | Grid calibration of CTM, PQ, SQ, and LTM on 29 and 30 October |
| `designs` | Runs every model for the cross-fitted (primary) and in-sample designs, two fixed parameter sets, a 1-s step, and the external recording |
| `evaluate` | Matched rows, paired tests, and scores for every design; checks that grid predictions equal the full runs |
| `reports` | Result tables (CSV) and figures (PDF, PNG) under `results/` |
| `runtime` | Wall-clock benchmark (not in the default run) |
| `paper` | LaTeX tables and figures under `output/`; also runs after `reports` or `runtime` |

The default is every stage except `runtime`. Preprocessed files and model
results are cached under `.cache/` and reused only when their inputs
(geometry, parameters, boundary counts, task layout, signal rule) are
unchanged. A rerun therefore skips finished work.

### Checking against the paper

`scripts/build_paper_assets.py --check` writes nothing. It compares:

- every LaTeX table, byte for byte, with the paper's own table files in
  `reference/tables/`;
- the data drawn in every figure with `reference/figure_data/`. PDFs embed
  their creation time, so the figures' data is compared, not the PDF files.

The runtime table depends on the machine, so it is reported but never
counted as a mismatch.

## Outputs

`results/` holds every result as CSV, grouped by topic: `comparison`,
`inputs`, `transfer`, `numerics`, `statistics`, and `calibration`. It
contains more detail than the paper. The repository includes the results
used in the manuscript; a rerun overwrites them, so `git diff` shows any
difference.

`output/` holds what the paper includes:

| File | Content |
|---|---|
| `tables/sample.tex` | Recordings, scored spans, and sample roles |
| `tables/density.tex`, `tables/flow.tex` | Link-density and downstream-flow MAE and RMSE per recording and pooled |
| `tables/within_link.tex` | Within-link density errors of CTM and PW |
| `tables/persistence.tex` | Persistence benchmark against the five models |
| `tables/settings.tex` | Common observation and evaluation settings |
| `tables/geometry.tex` | Link lengths and cells |
| `tables/ctm_pq.tex`, `tables/ctm_ltm.tex`, `tables/ctm_pw.tex` | Paired tests of CTM against PQ, LTM, and PW |
| `tables/effects.tex` | Effect sizes with Holm-adjusted *p*-values |
| `tables/parameters.tex` | Calibrated parameters |
| `tables/transfer.tex` | In-sample, held-out, and external errors |
| `tables/numerical.tex` | Sensitivity to the CFL limit and substeps |
| `tables/runtime.tex` | Wall-clock times (after the `runtime` stage) |
| `tables/resolution.tex`, `tables/signals.tex`, `tables/composition.tex`, `tables/objective.tex`, `tables/bandwidth.tex` | Supplementary diagnostics |
| `figures/link{1-4}_*.pdf` | Vehicle-speed distributions per link and recording |
| `figures/density_error_heatmaps_*.pdf`, `figures/flow_error_heatmaps_*.pdf` | Absolute-error heatmaps of the five models |
| `figures/calibration_sensitivity.pdf` | Density MAE along one-parameter slices of each calibration grid |
| `manifest.json` | SHA-256 checksums of every result file read and every file written |

### Not produced by this code

- The corridor map, the point-queue schematic, and the example
  fundamental diagrams. These are illustrations, not results.
- The table describing what each model receives. It is descriptive text.
- The appendix table that follows the results through earlier versions of the
  code. It depends on runs of those earlier versions.

## Running one step at a time

Every stage of `scripts/reproduce.sh` calls a module under `src/evaluation`
with `python -m`. [`src/evaluation/README.md`](src/evaluation/README.md)
documents each command and its output.

## Repository layout

```
src/
  preprocessing/   download, corridor geometry, through-traffic filtering, cells, boundary counts
  model/           PQ, SQ, CTM, LTM, PW and their parameters
  evaluation/      calibration, designs, matching, statistics, tables, figures
  visualization/   exploratory plotting (not used by the pipeline)
  common_utility/  units and signal helpers
scripts/
  reproduce.sh            the whole pipeline
  build_paper_assets.py   LaTeX tables, figures, and the --check comparison
results/           the computed results used in the manuscript (CSV)
output/manifest.json  SHA-256 checksums of the inputs and outputs of the build
reference/         the manuscript's tables and figure data, for --check
tests/             unit tests
traffic_lights.csv corridor intersections (lat, lon), north to south
```

## Data

pNEUMA: E. Barmpounakis and N. Geroliminis, "On the new era of urban traffic
monitoring with massive drone data: The pNEUMA large-scale field experiment,"
*Transportation Research Part C* 111 (2020) 50–71. The recordings are
published under CC BY 4.0 at <https://doi.org/10.5281/zenodo.10491409>. They
are downloaded by `src/preprocessing/zenodo_archive.py` and are not
redistributed here.

## License

The code is released under the MIT License (see `LICENSE`). The pNEUMA data
keeps its own CC BY 4.0 license.
