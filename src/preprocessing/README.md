# Geospatial Preprocessing Module

This module provides a robust framework for handling geospatial data within transportation networks. It enables the user to load intersection points, build links between them, segment links into spatial cells, and cache the results for efficient reuse. It is primarily designed to support traffic simulation and modeling applications that require a spatially structured network.

---

## 📦 Module Overview

### Key Components

- **DataLoader**: Main entry point for downloading, loading and processing the data from pNEUMA.
- **GeoLoader**: Main entry point for loading, processing, and saving geospatial data.
- **Link**: Represents a directed edge between two intersection points, optionally tagged with traffic light presence.
- **Cell**: Subdivision of a link used in traffic simulation models (e.g., CTM, LTM, PQ).
- **SpatialLine**: Abstract base class for any geospatial linear feature, including utility methods for transformations and measurements.
- **fill_missing_timestamps**: Utility to generate uniformly spaced time-series data with placeholder values.


The DataLoader class handles end-to-end traffic data preprocessing from raw downloads to structured simulation inputs. It supports five traffic simulation models: CTM, Point Queue (PQ), Spatial Queue (SQ), Link Transmission Model (LTM), and Payne-Whitham (PW).
Features:
* Download and cache raw pNEUMA trajectories from EPFL, with selective extraction from the official Zenodo archive when the form returns `Empty Dataset`
* Explode compressed trajectory columns into flat Polars DataFrames
* Clean and interpolate missing timestamps per vehicle
* Assign each coordinate to its closest link and cell using GeoLoader
* Filter vehicles that are not aligned with the main corridor
* Compute occupancy, entry/exit, and density statistics per cell and timestamp
* Detect traffic light status from average speed thresholds
* Aggregate cumulative vehicle counts for queue-based models
* Prepare task lists for each traffic simulation model (CTM, PQ, SQ, LTM, PW)

| Filename Suffix                              | Description                                 |
| -------------------------------------------- | ------------------------------------------- |
| `_exploded_v2.csv`                           | Flattened trajectory with numeric timestamps; retains tracks with no missing frames |
| `_withlinkcell_<hash>.csv`                   | Data joined with nearest link and cell IDs  |
| `_vehicle_on_corridor_<hash>.csv`            | Filtered vehicles moving along the corridor |
| `_density_entry_exit_<hash>.csv`             | Occupancy, entry/exit, density per cell     |
| `_link_boundary_counts_link_boundary_v1_<hash>.csv` | Arrivals to and departures from each link per 0.04-s frame |
| `_cumulative_counts_<params>_<hash>.csv`     | Link-level cumulative entry/exit counts     |
| `_traffic_light_status_<hash>.csv`           | Avg. speed per traffic-light per time       |
| `_processed_traffic_light_status_<hash>.csv` | Binary green/red status for traffic lights  |

### Inferred signal status

The signal field is inferred from the mean speed of the observed corridor vehicles on each link within `line_threshold` (20 m) of the intersection at which the link ends; it is not a controller phase record. Only vehicles on the controlled link, upstream of its stop line, count (`signal_rule="approach"`, cache suffix `signal_v4`). The earlier rule (`signal_rule="radius"`, `signal_v3`) also averaged vehicles that had already passed the intersection, so a vehicle stopped just beyond it, such as a dwelling taxi, could make the state red with no queue on the link. The state is assigned to the link that ends at the intersection (`DataLoader.approach_link`), because it governs departures from that link; states at the first intersection control no modelled link and are dropped. A mean speed below the configured threshold (default `0.5` in the trajectory speed unit) is coded `0` (red), and a speed at or above it is coded `1` (green). If no movement observation exists for a link and time, the status is null/`None` (unknown). Missing observations are never filled as red. The inference has not been independently checked against signal-controller timings, so analyses of phase effects should validate it first.

Model calculations leave the downstream boundary unconstrained when status is unknown and retain the status in their results. Exclude unknown-status records from comparisons that depend on signal phase. Signal and prepared-task caches use a `signal_v4` suffix, and model result caches record it, so files from earlier versions are not reused: `signal_v2` fixed missing times coded as red, `signal_v3` fixed states that had been assigned to the link starting at the intersection instead of the link ending there, and `signal_v4` excludes vehicles past the stop line.

### Geometry and link boundary counts

Link and cell lengths are measured in the local UTM zone (`GeoLoader.GEOMETRY_VERSION = 2`). The first geometry measured them in Web Mercator (EPSG:3857), which overstates lengths by 1/cos(latitude), about 27% in Athens. Each link is cut into ⌊L / `cell_length`⌋ equal cells (at least one), so no link ends in a short remainder cell. The geometry hash in every cache name changes with the version (`587a4b8b` for the current corridor; `aec40973` was version 1).

Nearest-link matching also assigns points just before the first intersection and just past the last one to the end links; `GeoLoader.outside_corridor_ends` removes them, so vehicles waiting at the first intersection are not counted on link 1.

A vehicle arrives on a link in the first frame in which it is on that link, and departs in the last one (`link_boundary_counts`). These counts come from link membership in consecutive 0.04-s frames, not from entries to the first cell or exits from the last cell, so a vehicle that leaves a link from any cell is counted once. The cumulative counts, the boundary inflows and outflows of every model, and the observed departures used for scoring all read them (`link_boundary_v1`, `boundary_v5`, `task_v6`).

The published download form lists October 24, 29, 30, and November 1, 2018;
October 28 is absent. The October 24 d1 file begins at 08:30. If the form POST
returns `Empty Dataset`, the downloader extracts the requested CSV by HTTP
range from the [official Zenodo record](https://zenodo.org/records/10491409).
The raw 0.04-second trajectory grid is distinct from the five-second model step.

The corridor filter removes tracks using a slope heuristic, tracks not seen on
every link, and tracks present in the first frame, after the points outside
the corridor ends have been dropped. These categories overlap and
do not reliably identify turns. `src.evaluation.corridor_audit` quantifies the
exclusions and checks boundary mass balance for each recording.
| `_prepared_*_tasks_*.json`                   | Final task files per traffic model          |

1. Initialize GeoLoader
```py
geo = GeoLoader(locations=[...], cell_length=25)
```

2. Initialize DataLoader
```py
from src.model.params import Parameters
from src.preprocessing.data_loader import DataLoader

params = Parameters()
dl = DataLoader(
    fp_location="d1",
    fp_date="20181029",
    fp_time="0800_0830",
    geo_loader=geo,
    params=params
)
```

3. Prepare Simulation Tasks
```py
dl.prepare("CTM", "d1", "20181029", "0800_0830")
tasks = dl.tasks
```

