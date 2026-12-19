"""
This is the main entry point for the application.
# It initializes the necessary components and starts the traffic simulation.
"""
import argparse
import logging
import subprocess
import sys
from multiprocessing import cpu_count
from shapely.geometry import Point as POINT
import polars as pl

from src.model.ctm import CTM
from src.model.point_queue import PointQueue
from src.model.spatial_queue import SpatialQueue
from src.model.ltm import LTM
from src.model.pw import PW
from src.model.params import Parameters
from src.common_utility.units import Units
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.geo_loader import GeoLoader
from src.visualization.plotter import Plotter

# from src.visualization.plotter import Plotter

def main():
    """
    Main function to initialize and configure the traffic simulation.

    This function sets up logging, loads intersection locations from a CSV file,
    initializes the GeoLoader and DataLoader with the required parameters, and
    defines simulation parameters using the Parameters class. It also initializes
    an argument parser for handling command-line arguments.

    Steps:
    1. Reads intersection locations from a CSV file and converts them into a list
        of POINT objects.
    2. Initializes a GeoLoader instance with the intersection locations and a
        specified cell length.
    3. Configures a DataLoader instance with file paths, dates, times, and the
        GeoLoader instance.
    4. Sets up simulation parameters such as vehicle length, free flow speed, wave
        speed, number of lanes, and jam density per link.
    5. Prepares an argument parser for handling command-line arguments.

    Note:
    - The CSV file containing intersection locations is expected to be located at
      `traffic_lights.csv`.
    - The POINT objects are created using the latitude and longitude values from
      the CSV file.
    """
    logging.basicConfig(level=logging.INFO)

    

    # Initialize argparse
    parser = argparse.ArgumentParser(description="Retrospective one-step traffic model evaluation (not a propagated forecast)")
    parser.add_argument(
        "--model",
        type=str,
        default="ctm"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50000
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, cpu_count()),
        help="Number of model worker processes"
    )
    parser.add_argument(
        "--fp-location",
        type=str,
        default="d1"
    )
    parser.add_argument(
        "--fp-date",
        type=str,
        default="20181029"
    )
    parser.add_argument(
        "--fp-time",
        type=str,
        default="0800_0830"
    )
    parser.add_argument(
        "--fp-geo",
        type=str,
        default="traffic_lights.csv"
    )
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Run a parameter sweep on observation-conditioned tasks"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=".cache",
        help="Directory to store cache files"
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=5.0,
        help="Simulation and evaluation time step in seconds"
    )
    parser.add_argument("--cell-length-m", type=float, default=None,
                        help="Fixed nominal cell length in meters; calibration uses one geometry for its grid")
    parser.add_argument("--calibration-grid-size", type=int, default=3,
                        help="Values per parameter axis; 3 means 81 combinations")
    parser.add_argument("--eval-date", type=str, default=None,
                        help="Optional held-out recording date for calibration")
    parser.add_argument("--eval-time", type=str, default=None,
                        help="Optional held-out recording time range for calibration")
    
    args = parser.parse_args()
    if (args.eval_date is None) != (args.eval_time is None):
        parser.error("--eval-date and --eval-time must be provided together")
    if args.eval_date is not None and not args.calibration:
        parser.error("--eval-date requires --calibration")
    if args.workers < 1 or args.batch_size < 1 or args.dt <= 0:
        parser.error("--workers, --batch-size, and --dt must be positive")
    if args.cell_length_m is not None and args.cell_length_m <= 0:
        parser.error("--cell-length-m must be positive")
    # Example usage

    
    intersection_locations = (
        pl.read_csv(args.fp_geo)
        .to_numpy()
        .tolist()
    )
    print(intersection_locations)
    intersection_locations = [
        POINT(loc[1], loc[0])
        for loc in intersection_locations
    ]
    
    
    batch_size = args.batch_size
    if len(args.model.split(",")) > 1:
        for model_name in args.model.split(","):
            command = [
                sys.executable, "-m", "src.main", "--model", model_name,
                "--fp-location", args.fp_location, "--fp-date", args.fp_date,
                "--fp-time", args.fp_time, "--fp-geo", args.fp_geo,
                "--batch-size", str(batch_size), "--cache-dir", args.cache_dir,
                "--dt", str(args.dt), "--workers", str(args.workers),
                "--calibration-grid-size", str(args.calibration_grid_size),
            ]
            if args.cell_length_m is not None:
                command.extend(["--cell-length-m", str(args.cell_length_m)])
            if args.eval_date is not None:
                command.extend(["--eval-date", args.eval_date, "--eval-time", args.eval_time])
            if args.calibration:
                command.append("--calibration")
            subprocess.run(command, check=True)
        return
    if args.model == "ctm":
        model = CTM(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
        )
        
    elif args.model == "pq":
        model = PointQueue(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
        )
        
    elif args.model == "sq":
        model = SpatialQueue(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
        )
    elif args.model == "ltm":
        model = LTM(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
        )
        
    elif args.model == "pw":
        model = PW(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
        )
    elif args.model == "actual":
        params = Parameters(
            cache_dir=args.cache_dir,
            dt=args.dt * Units.S,
        )
        geo = GeoLoader(
            locations=intersection_locations,
            cache=args.cache_dir,
            cell_length=args.cell_length_m or (params.dt * params.free_flow_speed).to(Units.M).value,
        )
        model = DataLoader(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
            geo_loader=geo,
            params=params
        )
        model.prepare_actuals(
            location=args.fp_location,
            date=args.fp_date,
            time=args.fp_time
        )
        plotter = Plotter(cache_dir=args.cache_dir)
        plotter.plot_actuals(
            model.tasks,
            recording=f"{args.fp_location}_{args.fp_date}_{args.fp_time}",
        )
        return
    

    else:
        raise ValueError(f"Model {args.model} not supported")
    num_processes = args.workers
    if not args.calibration:
        params = Parameters(cache_dir=args.cache_dir, dt=args.dt * Units.S)
        geo = GeoLoader(
            locations=intersection_locations,
            cache=args.cache_dir,
            cell_length=args.cell_length_m or (params.dt * params.free_flow_speed).to(Units.M).value,
        )
        model.dl = DataLoader(
            fp_location=args.fp_location,
            fp_date=args.fp_date,
            fp_time=args.fp_time,
            geo_loader=geo,
            params=params,
        )
        model.run_with_multiprocessing(num_processes=num_processes, batch_size=batch_size)
    else:
        # cache_dir, num_processes=None, batch_size=None, vehicle_length=5, num_lanes=1, dt=5, locations=None)
        model.run_calibration(cache_dir=args.cache_dir, locations=intersection_locations,
                              num_processes=num_processes, batch_size=batch_size,
                              vehicle_length=5, num_lanes=3, dt=args.dt,
                              cell_length_m=args.cell_length_m,
                              grid_size=args.calibration_grid_size,
                              evaluation_recording=(args.eval_date, args.eval_time) if args.eval_date else None)
if __name__ == "__main__":
    main()
