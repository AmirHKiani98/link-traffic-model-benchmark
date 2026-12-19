"""
traffic_model.py
This module defines the `TrafficModel` abstract base class, which serves as a 
blueprint for implementing traffic simulation models. It provides a structured 
interface for setting parameters, retrieving cell lengths, and predicting 
traffic flow.

Classes:
    TrafficModel: An abstract base class for traffic simulation models.

Usage:
    This module is intended to be extended by specific implementations of 
    traffic models. Subclasses must implement the `predict` method to define 
    the logic for traffic flow prediction.
Dependencies:
    - abc.abstractmethod: Used to define abstract methods.
    - src.model.params.Parameters: Represents configuration and settings for 
      the traffic model.
    - src.preprocessing.geo_loader.GeoLoader: Provides geographical data 
      related to the traffic model.
"""
import math
import os
import json
import logging
import itertools
import time
from abc import abstractmethod
from multiprocessing import Pool, cpu_count
from more_itertools import chunked
from rich.logging import RichHandler
import numpy as np
from tqdm import tqdm
from src.preprocessing.data_loader import DataLoader
from src.common_utility.units import Units
from src.visualization.plotter import Plotter
from src.model.params import Parameters
from src.preprocessing.geo_loader import GeoLoader
from src.evaluation.calibration import score_result_file
from typing import Optional
logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("rich")
class TrafficModel:
    """
    TrafficModel is an abstract base class that represents a traffic simulation model. 
    It provides a structure for defining traffic-related operations, such as setting parameters, 
    retrieving cell lengths, and predicting traffic flow. This class is designed to be extended 
    by specific implementations of traffic models.
    Attributes:
        geo_loader (GeoLoader): An instance of GeoLoader used to retrieve geographical data 
            related to the traffic model, such as cell lengths.
        params (Parameters): An instance of Parameters containing configuration and settings 
            for the traffic model.
    Methods:
        set_params(params):
            Updates the parameters of the traffic model with a new Parameters object.
        get_cell_length(cell_id, link_id):
            Retrieves the length of a specific cell within a link using the GeoLoader instance.
        predict(**args):
            Abstract method that must be implemented by subclasses to predict traffic flow 
            based on the model's logic and input arguments.
    """
    check = 0
    # A run is a collection of independent, observation-conditioned t -> t + dt
    # calculations. Subclasses may bump this when their cached results change.
    RESULT_CACHE_VERSION = None
    def __init__(
            self,
            dl: Optional[DataLoader] = None,
            fp_location: Optional[str] = None,
            fp_date: Optional[str] = None,
            fp_time: Optional[str] = None
        ):
        """
        Initialize the TrafficModel with a GeoLoader instance, Parameters object,
        and a DataLoader instance.
        Args:
            geo_loader (GeoLoader): An instance of GeoLoader for geographical data.
            params (Parameters): An instance of Parameters for model configuration.
            dl (DataLoader): An instance of DataLoader for loading data.
            fp_location (str): The location of the file.
            fp_date (str): The date of the file.
            fp_time (str): The time of the file.
        """
        self.dl = dl
        self.fp_location = fp_location
        self.fp_date = fp_date
        self.fp_time = fp_time
        # self.plotter = Plotter(
        #     cache_dir=self.dl.params.cache_dir,
        #     geo_loader=self.dl.geo_loader
        # )


    def get_cell_length(self, cell_id, link_id):
        """
        Get the length of a specific cell.

        Args:
            cell_id (int): The ID of the cell.
            link_id (int): The ID of the link.

        Returns:
            float: Length of the specified cell.
        """
        if not isinstance(self.dl, DataLoader):
            raise TypeError("DataLoader instance is not set.")
        
        return self.dl.geo_loader.get_cell_length(cell_id, link_id)


    def compute_outflow(
        self,
        free_flow_speed, dt, jam_density, wave_speed,
        max_flow, density_current, density_next=None
    ):
        """
        Computes the outflow of traffic based on the given parameters.

        Parameters:
            free_flow_speed (float): The speed of traffic under free-flow 
            conditions (e.g., vehicles per unit time).
            dt (float): The time step duration.
            jam_density (float): The maximum vehicle density (e.g., vehicles 
            per unit length) at which traffic is completely jammed.
            wave_speed (float): The speed at which traffic congestion 
            propagates backward.
            density_current (float): The current traffic density.
            density_next (float, optional): The traffic density at the next 
            location. Defaults to None.

        Returns:
            float: The computed outflow, which is the minimum of the maximum 
            flow, demand, and supply.
        """
        demand = free_flow_speed * density_current * dt
        if density_next is None:
            supply = math.inf
        else:
            supply = wave_speed * (jam_density - density_next) * dt
        return min(max_flow, demand, supply)


    def run_with_multiprocessing(self, num_processes=None, batch_size=None):
        """
        Run the `run()` method in parallel using batching and multiprocessing.

        Args:
            num_processes (int, optional): Number of worker processes. Defaults 
            to cpu_count().
            batch_size (int, optional): Number of tasks to process per batch. 
            If None, process all at once.

        Returns:
            list: Aggregated results from all batches.
        """
        if not isinstance(self.dl, DataLoader):
            raise TypeError("DataLoader instance is not set.")
        if not self.fp_date or not self.fp_location or not self.fp_time:
            raise ValueError("Location, date, and time must be provided.")
        self.dl.prepare(self.__class__.__name__, self.fp_location, self.fp_date, self.fp_time)
        args_list = self.dl.tasks
        
        if not args_list:
            print(f"Running {self.__class__.__name__} with current file running {self.dl.current_file_running['location']}_{self.dl.current_file_running['date']}_{self.dl.current_file_running['time']}_file_indications_{self.dl.geo_loader.get_hash_str()}_{self.dl.params.get_hash_str()}")
            raise ValueError("No tasks to process. Please provide a list of tasks.")
        if num_processes is None:
            num_processes = cpu_count()
        if batch_size is None:
            batch_size = int(len(args_list)/2)
        run_file_path = self.get_run_file_path()
        parent_dir = os.path.dirname(run_file_path)
        if not os.path.exists(parent_dir):
            os.makedirs(parent_dir)
        cache_version = self.RESULT_CACHE_VERSION
        if cache_version is not None:
            # Results depend on the boundary counts, the task layout, and the
            # signal inputs, which the parameter hash omits. The signal version
            # stays last: export_matched checks it as the suffix.
            cache_version = (f"{cache_version}:{getattr(self.dl, 'BOUNDARY_CACHE_VERSION', '')}"
                             f":{getattr(self.dl, 'TASK_SCHEMA_VERSION', '')}"
                             f":{getattr(self.dl, 'SIGNAL_CACHE_VERSION', '')}")
        version_file_path = run_file_path + ".version.json"
        params = self.dl.params
        all_lengths = [cell.get_length().to(Units.M).value
                       for link in self.dl.geo_loader.links.values()
                       for cell in link.cells.values()]
        settings = {
            "recording": f"{self.fp_location}_{self.fp_date}_{self.fp_time}",
            "model": self.__class__.__name__,
            "geo_hash": self.dl.geo_loader.get_hash_str(),
            "parameter_hash": params.get_hash_str(),
            "dt_seconds": params.dt.to(Units.S).value,
            "free_flow_speed_km_h": params.free_flow_speed.to(Units.KM_PER_HR).value,
            "wave_speed_km_h": params.wave_speed.to(Units.KM_PER_HR).value,
            "jam_density_veh_km": params.jam_density_link.to(Units.PER_KM).value,
            "capacity_veh_h": params.q_max.to(Units.PER_HR).value,
            "cell_length_min_m": min(all_lengths),
            "cell_length_max_m": max(all_lengths),
            "n_tasks": len(args_list),
            "n_workers": num_processes,
        }
        if os.path.exists(run_file_path):
            if cache_version is None:
                return []
            try:
                with open(version_file_path, "r", encoding="utf-8") as f:
                    cached_metadata = json.load(f)
                    cached_version = cached_metadata["result_cache_version"]
            except (OSError, ValueError, KeyError, TypeError):
                cached_version = None
            if cached_version == cache_version:
                if "settings" not in cached_metadata:
                    with open(version_file_path, "w", encoding="utf-8") as f:
                        json.dump({"result_cache_version": cache_version, "settings": settings}, f, indent=2)
                return []

        all_results = []
        started = time.perf_counter()
        with Pool(processes=num_processes) as pool:
            for batch in tqdm(
                chunked(args_list, batch_size),
                total=math.ceil(len(args_list) / batch_size),
                desc="Processing traffic model"
            ):
                results = pool.map(
                    type(self).run,
                    batch
                )
                all_results.extend(results)
        with open(run_file_path, "w", encoding="utf-8") as f:
            print(f"Saving results to {run_file_path}")
            json.dump(all_results, f, indent=4)
        if cache_version is not None:
            with open(version_file_path, "w", encoding="utf-8") as f:
                json.dump({"result_cache_version": cache_version,
                           "settings": settings,
                           "model_runtime_seconds": time.perf_counter() - started}, f, indent=2)
        return all_results

    @abstractmethod
    def predict(self, **args):
        """
        Abstract method to predict traffic flow.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @staticmethod
    @abstractmethod
    def run(args):
        """
        Abstract method to run the traffic model.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def compute_flow(self, **args):
        """
        Abstract method to compute flow.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def run_calibration(self, cache_dir, locations, num_processes=None, batch_size=None,
                        vehicle_length=5, num_lanes=3, dt=5, cell_length_m=None,
                        grid_size=3, evaluation_recording=None, score_links=(1, 2, 3, 4)):
        """Select density-MAE parameters on one recording and optionally evaluate a held-out one.

        The objective uses the primary comparison's basis: links ``score_links``
        and non-overlapping ``dt`` intervals starting at multiples of ``dt``.
        Pass ``score_links=None`` to score every link.
        """
        if not self.fp_date or not self.fp_location or not self.fp_time:
            raise ValueError("Location, date, and time must be provided.")
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        dt_quantity = dt * Units.S
        if cell_length_m is None:
            cell_length_m = (dt_quantity * (15 * Units.KM_PER_HR)).to(Units.M).value
        if cell_length_m <= 0:
            raise ValueError("cell_length_m must be positive")
        combinations = itertools.product(
            np.linspace(20, 40, grid_size),
            np.linspace(90 * 3, 150 * 3, grid_size),
            np.linspace(5, 20, grid_size),
            np.linspace(1000 * 3, 3000 * 3, grid_size),
        )
        recording = f"{self.fp_location}_{self.fp_date}_{self.fp_time}"
        report_path = os.path.join(cache_dir, "calibration", self.__class__.__name__, recording + ".json")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

        def parameters(values):
            return Parameters(
                free_flow_speed=values[0] * Units.KM_PER_HR,
                jam_density_link=values[1] * Units.PER_KM,
                wave_speed=values[2] * Units.KM_PER_HR,
                q_max=values[3] * Units.PER_HR,
                cache_dir=cache_dir,
                vehicle_length=vehicle_length * Units.M,
                num_lanes=num_lanes,
                dt=dt_quantity,
            )

        geo = GeoLoader(locations=locations, cache=cache_dir, cell_length=cell_length_m)
        link_lengths = {link_id: link.get_length().to(Units.M).value for link_id, link in geo.links.items()}
        report = {"model": self.__class__.__name__, "training_recording": recording,
                  "cell_length_m": cell_length_m, "dt_seconds": dt,
                  "objective": "link density MAE on non-overlapping dt intervals",
                  "score_links": None if score_links is None else list(score_links),
                  "runs": [], "selected": None,
                  "evaluation": None}
        for values in tqdm(combinations, total=grid_size ** 4, desc="Calibrating traffic model"):
            values = tuple(float(value) for value in values)
            self.dl = DataLoader(params=parameters(values), fp_location=self.fp_location,
                                 fp_date=self.fp_date, fp_time=self.fp_time, geo_loader=geo)
            self.run_with_multiprocessing(num_processes, batch_size)
            score = score_result_file(self.__class__.__name__, self.get_run_file_path(), link_lengths,
                                      links=score_links, grid_step_s=dt)
            candidate = {"free_flow_speed_km_h": values[0], "jam_density_veh_km": values[1],
                         "wave_speed_km_h": values[2], "capacity_veh_h": values[3], **score}
            report["runs"].append(candidate)
            if report["selected"] is None or score["mae"] < report["selected"]["mae"]:
                report["selected"] = candidate
            with open(report_path, "w", encoding="utf-8") as output:
                json.dump(report, output, indent=2)

        if evaluation_recording is not None:
            eval_date, eval_time = evaluation_recording
            selected = report["selected"]
            chosen = (selected["free_flow_speed_km_h"], selected["jam_density_veh_km"],
                      selected["wave_speed_km_h"], selected["capacity_veh_h"])
            self.fp_date, self.fp_time = eval_date, eval_time
            self.dl = DataLoader(params=parameters(chosen), fp_location=self.fp_location,
                                 fp_date=eval_date, fp_time=eval_time, geo_loader=geo)
            self.run_with_multiprocessing(num_processes, batch_size)
            report["evaluation"] = {"recording": f"{self.fp_location}_{eval_date}_{eval_time}",
                                    **score_result_file(self.__class__.__name__, self.get_run_file_path(), link_lengths,
                                                        links=score_links, grid_step_s=dt)}
            with open(report_path, "w", encoding="utf-8") as output:
                json.dump(report, output, indent=2)
        return report

    def get_run_file_path(self):
        """
        Get the file path of the run.

        Returns:
            str: The file path of the run.
        """
        if self.dl is None or self.dl.current_file_running is None:
            raise ValueError("DataLoader instance or current file running is not set.")
        return (
            (
                self.dl.params.cache_dir + "/"
                + self.__class__.__name__
                + "/"
                + self.dl.current_file_running["location"]
                + "_"
                + self.dl.current_file_running["date"]
                + "_"
                + self.dl.current_file_running["time"]
                + "_"
                + self.dl.geo_loader.get_hash_str()
                + "_"
                + self.dl.params.get_hash_str()
                + ".json"
            )
        )
