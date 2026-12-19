# 📊 Plotter Module for Traffic Model Visualization

The `Plotter` class visualizes one-step, observation-conditioned results from Point Queue, Spatial Queue, CTM, LTM, and PW. Plots compare each independent model calculation with the observed next state. Error plots measure retrospective fit; they do not measure propagated or prospective forecast accuracy. See [the evaluation protocol](../model/README.md#evaluation-protocol).

It supports:
- Generating per-model RMSE/error heatmaps
- Saving calibration errors
- Animating vehicle movements from raw trajectory data
- Persisting density RMSE in `all_errors.json` and flow MAE in `all_errors_flow.json`

---

## 📁 File Location
```bash
src/visualization/plotter.py
```

## Features
✅ Model-Specific Heatmap Generation
* PointQueue and SpatialQueue: error between sending/receiving flow and occupancy
* CTM: per-cell squared density error
* LTM: observed-versus-predicted link density and downstream flow from the current link-transmission output; legacy local-derivative caches retain their earlier plot path
* PW: squared error between predicted and next densities

✅ Error Logging
* Legacy per-model plots save density RMSE in veh/m and flow MAE in veh/h to `.cache/all_errors.json` and `.cache/all_errors_flow.json`.
* The matched five-model comparison and its `scores.csv` are the source for cross-model rankings. The current LTM link plots do not write to the legacy error stores.

✅ Vehicle Animation
* Plots a vehicle's movement over time based on lon/lat and trajectory data
* Saves animation as animation.gif

## Dependencies
This module is mainly dependent on `matploltib`, `searborn`, `polars`, `pandas`, `shapely` and `tqdm`.

## Example Usage
```py
from src.visualization.plotter import Plotter
plotter = Plotter(cache_dir=".cache")

plotter.plot_ltm(
    data_file_name="d1_20181029_0800_0830",
    hash_params="<parameter hash from result filename>",
    hash_geo="<geometry hash from result filename>",
    traffic_model="LTM"
)
```
## Output structure
.cache/
├── all_errors.json
├── results/
│   └── {data_file_name}/
│       └── {ModelName}/
│           ├── error.png
│           └── Link_{id}.png
