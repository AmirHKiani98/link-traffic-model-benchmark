# Traffic Models (`src/model/`)

This module implements various **macroscopic traffic flow models** for one-step evaluation on the pNEUMA dataset. Each model inherits from `TrafficModel`, which defines the model interface and task orchestration.

## Evaluation protocol

The target for a task timestamped `t` is the observed state at `t + dt` (`dt` comes from the configured model parameters). Tasks are evaluated independently in multiprocessing workers. The output field `new_occupancy` or `new_densities` is the one-step model result; `next_occupancy` or `next_densities` is the observed reference. The result of one task is **not** used to initialize the next timestamp.

This is a retrospective, observation-conditioned reconstruction. The allowed input source for this experiment is the **complete recorded trajectory**, including measurements made during the target interval. It has no as-of-`t` observation cutoff. In particular:

| Model | Observations supplied to each calculation |
| --- | --- |
| CTM | Observed cell occupancy at `t`, first-cell inflow measured over `(t, t + dt]` using the entry timestamps, and light status inferred from observed traffic speeds. |
| PQ, SQ | Observed current link occupancy, measured boundary inflow over `(t, t + dt]`, cumulative upstream/downstream counts, and inferred light status. The shifted upstream count lookup can reach after `t` when link travel time is shorter than `dt`. SQ uses observed current occupancy for its conservation update. |
| PW | Observed cell densities and cell speeds at each `t`, measured first-cell inflow, and inferred light status. Missing cell speeds use the latest earlier observation, or zero before the first observation. |
| LTM | Observed current link occupancy, measured boundary inflow over `(t, t + dt]`, current and characteristic-offset cumulative boundary counts, and inferred light status. The CLI now produces link occupancy and downstream interval flow. The legacy local finite-difference function remains available separately. |

The next-state occupancy and actual outflow fields are retained as evaluation references. Their presence in task dictionaries does not make them valid forecast inputs. Current code should not be described as a prospective or propagated forecast, and errors should not be interpreted as forecast accuracy. A forecast experiment would require an as-of-`t` cutoff, a defined source for future boundary and signal inputs, sequential state propagation, and a separate evaluation split.

Signal status has one convention in all models: `0` blocks outflow at a red light, `1` allows outflow, and `None` means the movement-based phase inference is unavailable. Unknown status does not impose a red-light restriction; it remains in result records for filtering. The inferred status is not an independently observed controller phase. CTM also uses the link's `is_tl` flag to decide whether to apply a red restriction. Result caches are versioned to prevent reuse of predictions computed with the previous CTM signal inversion.

CTM computes sending and receiving rates from each cell's actual length and uses enough internal substeps to satisfy `step_seconds * max(free_flow_speed, wave_speed) <= min(cell_length_m)`. Its result includes `internal_substeps`; the task still advances by the configured `dt`. PW moves cell densities at the observed cell speeds at `t` in the fewest substeps for which `speed * step_seconds <= cell_length` in every cell (CFL condition), with the speeds held fixed during the step; each interface carries the same count out of one cell and into the next, and a red light closes the downstream flux. `substeps=1` runs a single explicit step, which violates the CFL condition, and is used only for sensitivity checks; `courant_limit` (CTM and PW) and `substeps` (CTM) shorten or fix the substeps for the same purpose. These numerical changes invalidate older CTM and PW task/result caches (PW result cache version 7).

The default simulation step is 5 s in `Parameters`, the CLI, and `src/runner.py`. Trajectory sampling is a separate 0.04 s preprocessing grid. The per-cell CTM output records its actual cell lengths, internal substep count, configured step, and wave/free-flow speeds. The manuscript must state the settings from the result files used for each table.
Each model result also has a `.version.json` companion with recording, parameter
hash, speed, jam density, capacity, worker count, sample count, actual minimum
and maximum cell lengths, and model runtime. Calibration uses fixed cell geometry
across its parameter grid, selects the lowest density MAE on the training
recording, and optionally evaluates that selection on another recording.

## 📁 Module Structure

src/model/
├── traffic_model.py # Abstract base class defining the model interface
├── point_queue.py # Point Queue (PQ) model
├── spatial_queue.py # Spatial Queue (SQ) model
├── ctm.py # Cell Transmission Model (CTM)
├── ltm.py # Link Transmission Model (LTM)
├── pw.py # Payne-Whitham second-order model
├── params.py # Configuration and parameter class for simulations


---

## 📌 Core Concepts

### `TrafficModel` (Abstract Base Class)

This is the base class that all models must inherit from. It provides:

- Initialization of simulation context (location, time, data loader, plotter)
- Utility methods for computing outflow and retrieving geo-information
- Multiprocessing-based independent one-step evaluation
- Calibration workflow across parameter grids
- Caching and result serialization
- Abstract methods: `predict`, `compute_flow`, `run`

---

## Implemented Models

### 1. **Point Queue (PQ)**
- Simplified model with single density and flow per link per timestep.
- Ignores spatial variation.
- Fastest to compute, ideal for large-scale networks.

### 2. **Spatial Queue (SQ)**
- Builds upon PQ with receiving flow constraints.
- Accounts for downstream capacity limitations and jam densities.
- Suitable for corridor-level congestion studies.

### 3. **Cell Transmission Model (CTM)**
- Discretizes links into cells.
- Captures shockwave propagation and spatial queue buildup.
- Good trade-off between resolution and performance.

### 4. **Link Transmission Model (LTM)**
- Uses upstream cumulative counts shifted by link free-flow travel time to bound sending.
- Uses downstream cumulative counts shifted by backward-wave travel time and jam storage to bound receiving.
- Emits one link occupancy and downstream interval flow per task for matched evaluation.

### 5. **Payne-Whitham (PW)**
- A second-order macroscopic model that accounts for speed, density, and acceleration.
- More sensitive to parameter tuning.
- Useful for capturing advanced driver behavior and velocity waves.

---

## Calibration & Evaluation

The base class includes a method:
```python
model.run_calibration()
```
which performs a grid search across combinations of:
* Free-flow speed (u_f)
* Jam density (k_j)
* Wave speed (w)
* Maximum flow rate (q_max)

Parameter sweeps use the same retrospective tasks. Cached results can be visualized with the Plotter class; these errors are conditional fit measures, not held-out forecast metrics. The SQ result cache is versioned so results produced before its occupancy correction are recalculated.

## Parameter Management

The Parameters class in params.py:
* Stores and validates simulation parameters
* Computes derived quantities such as:
* Time step duration
* Flow capacity
* Jam density per cell
* Automatically saves metadata to .cache/params/ as JSON using a hash of parameter values.

## Running a Model
```py
from src.model.spatial_queue import SpatialQueue
from src.preprocessing.data_loader import DataLoader

dl = DataLoader(...)
model = SpatialQueue(dl, fp_location="region1", fp_date="2024-10-24", fp_time="08:00")
model.run_with_multiprocessing()
```
## Outputs
Each model outputs:
* Link-level or cell-level flow/density/inflow/outflow
* JSON result files stored in:
```bash
.cache/{ModelName}/{location_date_time}_{geo_hash}_{param_hash}.json
```
* Plots for density error and model behavior using `Plotter` class.
