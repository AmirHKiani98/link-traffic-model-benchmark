"""
This module provides the `DataLoader` class, which is designed to handle the downloading, 
caching, and validation of traffic data files from a specified remote server. 
The `DataLoader` class includes methods for:
- Validating input parameters such as location, date, and time.
- Constructing download URLs and payloads.
- Downloading files and storing them in a local cache directory.
- Checking the existence and integrity of cached files.
The module is intended for use in scenarios where traffic data needs to be 
retrieved programmatically and efficiently managed in a local environment.
Example:
    To use the `DataLoader` class, initialize it with the desired parameters:
"""
import os
import glob
import json
import fcntl
from contextlib import ExitStack
from copy import deepcopy
from math import atan2, degrees
from multiprocessing import Pool, cpu_count
from collections import defaultdict
import logging
from typing import Optional
import chardet
from sklearn.linear_model import LinearRegression
from more_itertools import chunked
from shapely.geometry import Point as POINT
import requests
from tqdm import tqdm
import numpy as np
import polars as pl
from rich.logging import RichHandler
from src.preprocessing.geo_loader import GeoLoader
from src.model.params import Parameters
from src.preprocessing.utility import fill_missing_timestamps
from src.preprocessing.zenodo_archive import download_csv_from_zenodo
from src.common_utility.units import Units
from src.common_utility.signal import normalize_status
from src.common_utility.utility import convert_keys_to_float
logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("rich")

def link_boundary_counts(frames: pl.DataFrame, link_ids, time_interval=0.04) -> pl.DataFrame:
    """Per link and frame: arrivals, departures, and vehicles on the link.

    ``frames`` has one row per vehicle and frame (track_id, trajectory_time,
    link_id). A missing frame counts as leaving the link and arriving again,
    as in the cell counts. Every link in ``link_ids`` gets a row at every
    frame between the first and last frame of ``frames``.
    """
    frames = frames.with_columns(
        (pl.col("trajectory_time") / time_interval).round().cast(pl.Int64).alias("tick"))
    if frames.select(pl.struct("track_id", "tick").is_duplicated().any()).item():
        raise ValueError("A vehicle has two rows at one frame")
    frames = frames.sort(["track_id", "tick"]).with_columns(
        pl.col("tick").shift(1).over("track_id").alias("previous_tick"),
        pl.col("link_id").shift(1).over("track_id").alias("previous_link"),
        pl.col("tick").shift(-1).over("track_id").alias("next_tick"),
        pl.col("link_id").shift(-1).over("track_id").alias("next_link"),
    )
    arrives = ((pl.col("previous_tick") != pl.col("tick") - 1) | (pl.col("previous_link") != pl.col("link_id"))
               ).fill_null(True)
    departs = ((pl.col("next_tick") != pl.col("tick") + 1) | (pl.col("next_link") != pl.col("link_id"))
               ).fill_null(True)
    counts = frames.group_by(["link_id", "tick"]).agg(
        arrives.cast(pl.Int64).sum().alias("link_entry_count"),
        departs.cast(pl.Int64).sum().alias("link_exit_count"),
        pl.len().cast(pl.Int64).alias("on_link"),
    )
    first, last = frames["tick"].min(), frames["tick"].max()
    grid = pl.DataFrame({"link_id": [int(link) for link in link_ids]}).join(
        pl.DataFrame({"tick": pl.int_range(first, last + 1, eager=True).cast(pl.Int64)}), how="cross")
    return (grid.join(counts.with_columns(pl.col("link_id").cast(pl.Int64)), on=["link_id", "tick"], how="left")
            .with_columns(pl.col("link_entry_count", "link_exit_count", "on_link").fill_null(0),
                          (pl.col("tick") * time_interval).round(2).alias("trajectory_time"))
            .select("link_id", "trajectory_time", "link_entry_count", "link_exit_count", "on_link")
            .sort(["link_id", "trajectory_time"]))


class DataLoader:
    """
    DataLoader is a class designed to handle the downloading and caching of traffic data files 
    from a specified remote server. It validates input parameters, constructs appropriate 
    download URLs, and ensures that files are downloaded and stored in a local cache directory. 
    The class also provides methods to check the existence and integrity of cached files.
    Attributes:
        base_url (str): The base URL for downloading files.
        fp_location (list): List of location identifiers.
        fp_date (list): List of dates in the format 'yyyymmdd'.
        fp_time (list): List of time ranges in the format 'hhmm_hhmm'.
        files_list (dict): Dictionary to store information about downloaded files.
    """
    # signal_v4: a link's stop-line state is inferred only from vehicles on that
    # link near its downstream node. signal_v3 also averaged vehicles that had
    # already passed the node, so a vehicle stopped just beyond it (a dwelling
    # taxi, a parked car) could make the state red with no queue on the link.
    SIGNAL_CACHE_VERSION = "signal_v4"
    SIGNAL_RULES = {"approach": "signal_v4", "radius": "signal_v3"}
    # boundary_v5 / task_v6 / link_boundary_v1: link arrivals and departures
    # are counted when a vehicle's link changes. boundary_v4 and task_v5 used
    # the first cell's entries and the last cell's exits, which miss vehicles
    # assigned to the next link before they reach the last cell.
    BOUNDARY_CACHE_VERSION = "boundary_v5"
    TASK_SCHEMA_VERSION = "task_v6"
    LINK_BOUNDARY_VERSION = "link_boundary_v1"
    PREPROCESSING_CACHE_VERSION = 2
    def __init__(
        self,
        fp_location: str | list,
        fp_date: str | list,
        fp_time: str | list,
        geo_loader: GeoLoader,
        params: Parameters,
        line_threshold=20,
        time_interval=0.04,
        traffic_light_speed_threshold=0.5,
        test_row_numbers=10,
        signal_rule="approach"
    ):
        """
        Initializes the DataLoader with the specified parameters.

        Args:
            fp_location (str | list): Specifies the location identifier(s).
            fp_date (str | list): Specifies the date(s) in the format 'yyyymmdd'.
            fp_time (str | list): Specifies the time range(s) in the format 'hhmm_hhmm'.
            cache_dir (str, optional): Directory where downloaded files will be cached. Defaults to
            ".cache".
        """
        if signal_rule not in self.SIGNAL_RULES:
            raise ValueError(f"Unknown signal rule {signal_rule!r}; choose from {sorted(self.SIGNAL_RULES)}")
        self.signal_rule = signal_rule
        self.SIGNAL_CACHE_VERSION = self.SIGNAL_RULES[signal_rule]
        self.line_threshold = line_threshold
        self.time_interval = time_interval
        self.traffic_light_speed_threshold = traffic_light_speed_threshold
        self.test_row_numbers = test_row_numbers
        self.params = params
        self.geo_loader = geo_loader
        self.base_url = "https://open-traffic.epfl.ch/wp-content/uploads/mydownloads.php"
        self.fp_location = [fp_location] if isinstance(fp_location, str) else fp_location
        self.fp_date = [fp_date] if isinstance(fp_date, str) else fp_date
        self.fp_time = [fp_time] if isinstance(fp_time, str) else fp_time

        # Dicts:
        self.files_dict = {}
        self.current_file_running = {}
        self.density_exit_entry_files_dict = {}
        self.link_boundary_files_dict = {}
        self.traffic_light_status_file_dict = {}
        self.cell_cummulative_counts_file = {}
        self.test_files = defaultdict(list)
        self.traffic_light_status_dict = {}
        self.cell_vector_occupancy_or_density_dict = {}
        self.link_cumulative_counts_file = {}
        self.cell_entries_dict = {}
        self.first_cell_inflow_dict = {}
        self.next_timestamp_occupancy_dict = {}
        self.cumulative_counts_dict = {}
        self.cell_exits_dict = {}
        self.tasks = {}
        self.exit_cells_files_dict = {}
        self.exit_links_files_dict = {}
        self.ltm_epsilon = None
        self.temp_df = None
        self.df = pl.DataFrame({})
        self._validate_inputs()
        # One recording may be requested by several model processes. Hold its
        # lock through cache invalidation and all derived-file writes.
        with ExitStack() as locks:
            keys = sorted((location, date, time)
                          for location in self.fp_location
                          for date in self.fp_date
                          for time in self.fp_time)
            for location, date, time in keys:
                lock_path = os.path.join(self.params.cache_dir,
                                         self._get_filename(location, date, time) + "_preprocessing.lock")
                lock_file = locks.enter_context(open(lock_path, "a+", encoding="utf-8"))
                fcntl.flock(lock_file, fcntl.LOCK_EX)
            self._invalidate_stale_preprocessing_cache()
            self._download_all_files()
            self._load_dataframe()
            self._mark_preprocessing_cache_current()

    def _preprocessing_marker(self, location, date, time):
        return os.path.join(self.params.cache_dir,
                            self._get_filename(location, date, time) + "_preprocessing_version.json")

    def _invalidate_stale_preprocessing_cache(self):
        """Discard derived files made by the old string-time trajectory expansion."""
        for location in self.fp_location:
            for date in self.fp_date:
                for time in self.fp_time:
                    marker = self._preprocessing_marker(location, date, time)
                    try:
                        with open(marker, encoding="utf-8") as source:
                            version = json.load(source)["version"]
                    except (OSError, ValueError, KeyError):
                        version = None
                    if version == self.PREPROCESSING_CACHE_VERSION:
                        continue
                    stem = self._get_filename(location, date, time)
                    for path in glob.glob(os.path.join(self.params.cache_dir, stem + "_*")):
                        if os.path.isfile(path) and not path.endswith("_preprocessing.lock"):
                            os.remove(path)
                    for model in ("CTM", "PointQueue", "SpatialQueue", "LTM", "PW"):
                        for path in glob.glob(os.path.join(self.params.cache_dir, model, stem + "_*")):
                            if os.path.isfile(path):
                                os.remove(path)

    def _mark_preprocessing_cache_current(self):
        for location in self.fp_location:
            for date in self.fp_date:
                for time in self.fp_time:
                    with open(self._preprocessing_marker(location, date, time), "w", encoding="utf-8") as output:
                        json.dump({"version": self.PREPROCESSING_CACHE_VERSION}, output)

    def _validate_inputs(self):
        """
        Validates the input attributes of the class instance.
        """
        for location in self.fp_location:
            if not (location.startswith("d") and (location[1:].isdigit() or location == "dX")):
                raise ValueError(f"Invalid fp_location: {location}")
        for date in self.fp_date:
            if len(date) != 8 or not date.isdigit():
                raise ValueError(f"Invalid fp_date format: {date}")
        for time in self.fp_time:
            if not (time.endswith("00") or time.endswith("30")):
                raise ValueError(f"Invalid fp_time format: {time}")

    def _build_payload(self, location, date, time) -> str:
        """
        Constructs a payload string with file processing location, date, and time.
        """
        return f"fpLocation={location}&fpDate={date}&fpTime={time}"

    def _get_download_url(self, location, date, time) -> str:
        """
        Constructs and returns the full download URL.
        """
        return f"{self.base_url}?{self._build_payload(location, date, time)}"

    def _get_filename(self, location, date, time) -> str:
        """
        Constructs and returns the filename.
        """
        return f"{location}_{date}_{time}"

    def get_cached_filepath(self, location, date, time) -> str:
        """
        Constructs and returns the full file path for a cached file.
        """
        filename = self._get_filename(location, date, time) + ".csv"
        return os.path.join(self.params.cache_dir, filename)

    def check_file_exists_in_cache(self, location, date, time) -> bool:
        """
        Check if the cached file exists in the specified location.
        """
        return os.path.isfile(self.get_cached_filepath(location, date, time))

    def check_file_is_correct(self, downloaded_loc):
        """
        Check for the expected pNEUMA CSV header, not just an HTTP 200 body.
        """
        with open(downloaded_loc, "r", encoding="utf-8") as f:
            first_line = f.readline()
            valid = first_line.startswith("track_id; type; traveled_d; avg_speed;")
        if not valid:
            os.remove(downloaded_loc)
            return False
        return True

    def _download_file(self, location, date, time) -> str:
        """
        Downloads a file from a specified URL and saves it to a local cache.
        """
        cached_path = self.get_cached_filepath(location, date, time)
        if self.check_file_exists_in_cache(location, date, time):
            if self.check_file_is_correct(cached_path):
                return cached_path

        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
            "(KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
            "Referer": "https://open-traffic.epfl.ch/index.php/downloads/",
            "Origin": "https://open-traffic.epfl.ch",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "*/*"
        }

        try:
            with requests.post(
                self.base_url, headers=headers,
                data=self._build_payload(location, date, time),
                stream=True, timeout=20,
            ) as response:
                if response.status_code == 200:
                    temporary = cached_path + ".part"
                    try:
                        with open(temporary, "wb") as output:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    output.write(chunk)
                        if self.check_file_is_correct(temporary):
                            os.replace(temporary, cached_path)
                            return cached_path
                    finally:
                        if os.path.exists(temporary):
                            os.remove(temporary)
        except requests.exceptions.RequestException as error:
            logger.warning("EPFL download failed for %s: %s", self._get_filename(location, date, time), error)

        logger.info("Using the official Zenodo archive for %s", self._get_filename(location, date, time))
        downloaded = download_csv_from_zenodo(location, date, time, cached_path)
        if not self.check_file_is_correct(downloaded):
            raise ValueError(f"Zenodo returned an invalid pNEUMA CSV for {location}_{date}_{time}")
        return downloaded

    def _download_all_files(self):
        """
        Downloads all files for the specified combinations of location, date, and time.
        """
        total_files = len(self.fp_location) * len(self.fp_date) * len(self.fp_time)
        with tqdm(total=total_files, desc="Loading the files", position=0, leave=True) as pbar:
            for location in self.fp_location:
                for date in self.fp_date:
                    for time in self.fp_time:
                        # Use tuple instead of set as dictionary key
                        raw_data_file_path = self._download_file(location, date, time)
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(raw_data_file_path,
                            location,
                            date,
                            time,
                            what_test="raw_data_file_path")
                        )

                        exploded_file_address = self._explode_dataset(
                            raw_data_file_path, location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(exploded_file_address,
                            location,
                            date,
                            time,
                            what_test="exploded_file_address")
                        )
                        processed_file_address = self._process_link_cell(
                            exploded_file_address, location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(processed_file_address,
                            location,
                            date,
                            time,
                            what_test="processed_file_address")
                        )
                        vehicle_on_corridor = self._get_vehicle_on_corridor_df(
                            processed_file_address, location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(vehicle_on_corridor,
                            location, date, time,
                            what_test="vehicle_on_corridor")
                        )
                        removed_vehicles_on_minor_roads = self._fully_process_vehicles(
                            vehicle_on_corridor,
                            location,
                            date,
                            time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(
                                removed_vehicles_on_minor_roads,
                                location,
                                date,
                                time,
                                what_test="removed_vehicles_on_minor_roads"
                            )
                        )
                        self.files_dict[
                            (location, date, time)
                        ] = removed_vehicles_on_minor_roads

                        self.get_headways_per_cell(location, date, time)
                        
                        self.density_exit_entry_files_dict[
                            (location, date, time)
                        ] = self._write_density_entry_exit_df(
                            removed_vehicles_on_minor_roads, location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(
                                self.density_exit_entry_files_dict[(location, date, time)],
                                location,
                                date,
                                time,
                                what_test="density_entry_exit"
                            )
                        )
                        self.link_boundary_files_dict[
                            (location, date, time)
                        ] = self.get_link_boundary_counts_file(
                            removed_vehicles_on_minor_roads, location, date, time
                        )
                        self.link_cumulative_counts_file[
                            (location, date, time)
                        ] = self.get_cummulative_counts_file(
                            location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(
                                self.link_cumulative_counts_file[(location, date, time)],
                                location,
                                date,
                                time,
                                what_test="link_cumulative_counts"
                            )
                        )
                        self.cell_cummulative_counts_file[(location, date, time)] = self.get_cell_cummulative_counts_file(location, date, time)
                        
                        # TODO: Test should be added
                        unprocessed_traffic_file = self._get_traffic_light_status(
                            removed_vehicles_on_minor_roads, location, date, time
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(unprocessed_traffic_file,
                            location,
                            date,
                            time,
                            what_test="unprocessed_traffic_light_status")
                        )
                        # _get_processed_traffic_light_status
                        self.traffic_light_status_file_dict[(location, date, time)] = (
                            self._get_processed_traffic_light_status(
                                unprocessed_traffic_file, location, date, time
                            )
                        )
                        self.test_files[(location, date, time)].append(
                            self._get_test_df(
                                self.traffic_light_status_file_dict[(location, date, time)],
                                location, date, time,
                                what_test="processed_traffic_light_status"
                            )
                        )

                        self.exit_cells_files_dict[
                            (location, date, time)
                        ] = self.get_exit_cell(
                            location, date, time
                        )
                        # self.test_files[(location, date, time)].append(
                        #     self._get_test_df(
                        #         self.exit_cells_files_dict[(location, date, time)],
                        #         location, date, time,
                        #         what_test="exit_cells"
                        #     )
                        # )

                        self.exit_links_files_dict[
                            (location, date, time)
                        ] = self.get_exit_link(
                            location, date, time
                        )
                        # self.test_files[(location, date, time)].append(
                        #     self._get_test_df(
                        #         self.exit_links_files_dict[(location, date, time)],
                        #         location, date, time,
                        #         what_test="exit_links"
                        #     )
                        # )

                        
                        pbar.update(1)
        self.df.clear()
        self.df = pl.DataFrame({})

    def _get_trajectory_dataframe(self,
                              track_id,
                              veh_type,
                              traveled_d,
                              avg_speed,
                              trajectory):
        if len(trajectory) % 6 != 0:
            start_preview = trajectory[:6]
            end_preview = trajectory[-6:] if len(trajectory) > 6 else []
            raise ValueError(
                f"[Error] Malformed trajectory (len={len(trajectory)}):\n"
                f"  Start: {start_preview}\n"
                f"  End:   {end_preview}"
            )

        data = defaultdict(list)
        for jndex, item in enumerate(trajectory):
            field_index = jndex % 6
            if field_index == 0:
                data["lat"].append(item)
            elif field_index == 1:
                data["lon"].append(item)
            elif field_index == 2:
                data["speed"].append(item)
            elif field_index == 3:
                data["lon_acc"].append(item)
            elif field_index == 4:
                data["lat_acc"].append(item)
            elif field_index == 5:
                data["trajectory_time"].append(round(float(item), 2))
                data["track_id"].append(track_id)
                data["veh_type"].append(veh_type)
                data["traveled_d"].append(traveled_d)
                data["avg_speed"].append(avg_speed)
        return pl.DataFrame(data)

    def prepare_explode_dataset(self, raw_data_location):
        """
        Processes a raw data file and constructs a concatenated Polars DataFrame
        from its contents.

        This method reads a file line by line, skipping the header, and parses
        each line into its components: track ID, vehicle type, traveled distance,
        average speed, and trajectory points. For each line, it generates a
        DataFrame using the `_get_trajectory_dataframe` method and concatenates
        it to a local DataFrame.

        Args:
            raw_data_location (str): The file path to the raw data file to be
            processed.

        Returns:
            pl.DataFrame: A Polars DataFrame containing the processed and
            exploded dataset.
        """
        local_df = pl.DataFrame({})
        with open(raw_data_location, "r", encoding="utf-8") as f:
            for i, line in enumerate(tqdm(f, desc="Processing...")):
                if i != 0:
                    split = line.strip("\n").strip(" ").split("; ")
                    track_id = split[0]
                    veh_type = split[1]
                    traveled_d = split[2]
                    avg_speed = split[3]
                    trajectory = [v.strip(";").strip("") for v in split[4:]]
                    dataframe = self._get_trajectory_dataframe(
                        track_id,
                        veh_type,
                        traveled_d,
                        avg_speed,
                        trajectory
                    )
                    local_df = pl.concat([local_df, dataframe])
        local_df = local_df.with_columns(
            pl.col("trajectory_time").cast(pl.Float64),
            *[pl.col(name).cast(pl.Float64) for name in
              ("lat", "lon", "speed", "lon_acc", "lat_acc", "traveled_d", "avg_speed")],
        )
        unique_times = local_df["trajectory_time"].unique().sort()
        groups = local_df.group_by("track_id")
        no_track_ids = groups.n_unique().height
        completed_groups = []
        for name, group in tqdm(groups, total=no_track_ids, desc="Adding the timestamp that doesnt exist"):
            group = group.sort("trajectory_time")
            max_time_in_group = group["trajectory_time"].max()
            min_time_in_group = group["trajectory_time"].min()
            group_times = group["trajectory_time"]
            group_time_set = set(group_times)
            valid_global_times = [
                t for t in unique_times 
                if min_time_in_group <= t <= max_time_in_group
            ]
            missing_times = sorted(set(valid_global_times) - group_time_set)
            if not missing_times:
                completed_groups.append(group)
                continue
            missing_times = np.array(missing_times, dtype=float)
            latitudes = group["lat"]
            longitudes = group["lon"]
            acc_lat = group["lat_acc"]
            acc_lon = group["lon_acc"]
            speeds = group["speed"]

            
            track_id = str(group["track_id"][0])
            veh_type = str(group["veh_type"][0])
            traveled_d = float(group["traveled_d"][0])
            avg_speed = float(group["avg_speed"][0])
            times_np = np.array(group_times, dtype=float)
            lats_np = np.array(latitudes, dtype=float)
            lons_np = np.array(longitudes, dtype=float)
            acc_lat_np = np.array(acc_lat, dtype=float)
            acc_lon_np = np.array(acc_lon, dtype=float)
            speeds_np = np.array(speeds, dtype=float)
            interp_lats = np.interp(missing_times, times_np, lats_np)
            interp_lons = np.interp(missing_times, times_np, lons_np)
            interp_speeds = np.interp(missing_times, times_np, speeds_np)
            interp_lat_accs = np.interp(missing_times, times_np, acc_lat_np)
            interp_lon_accs = np.interp(missing_times, times_np, acc_lon_np)
            interpolated_rows = [
                {
                    "lat": float(lat),
                    "lon": float(lon),
                    "speed": float(speed),
                    "lon_acc": float(lon_acc),
                    "lat_acc": float(lat_acc),
                    "trajectory_time": float(time),
                    "track_id": str(track_id),
                    "veh_type": str(veh_type),
                    "traveled_d": traveled_d,
                    "avg_speed": avg_speed,
                }
                for lat, lon, speed, lon_acc, lat_acc, time in zip(
                    interp_lats, interp_lons, interp_speeds,
                    interp_lon_accs, interp_lat_accs, missing_times
                )
            ]
            completed_group = pl.concat([group, pl.DataFrame(interpolated_rows)])
            completed_groups.append(completed_group)
        return pl.concat(completed_groups)

    def _explode_dataset(self, raw_data_location, location, date, time):
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) + "_exploded_v2.csv"
        )
        if os.path.isfile(file_address):
            return file_address
        local_df = self.prepare_explode_dataset(raw_data_location)
        local_df.write_csv(file_address)
        return file_address

    def _load_dataframe(self):
        """
        Loads and concatenates multiple CSV files into a single DataFrame.

        This method iterates over a list of file metadata (`self.files_dict`),
        where each entry contains
        a tuple of (location, date, time) and the corresponding file address.
        It reads each CSV file, adds metadata columns (`location`, `data`, and `time`),
        and concatenates the resulting DataFrame
        to `self.df`.
        Returns:
            polars.DataFrame: A concatenated DataFrame containing data from all the CSV files, 
            with additional metadata columns.
        """
        dataframes = []
        for (_, _, _), file_address in self.files_dict.items():
            read_csv = pl.read_csv(file_address)
            dataframes.append(read_csv)
        if dataframes:
            self.df = pl.concat(dataframes)
        return self.df

    def _process_link_cell(self, exploded_file_address, location, date, time):
        """
        Processes the link and cell data from the DataFrame.
        This method is responsible for loading the geospatial data
        and finding the closest links and cells for each point in the DataFrame.
        """
        processed_file_path = (
            os.path.join(
            self.params.cache_dir,
            f"{self._get_filename(location, date, time)}_withlinkcell_"
            f"{self.geo_loader.get_hash_str()}.csv"
            )
        )
        if os.path.isfile(processed_file_path):
            return (
                processed_file_path
            )

        df = self._find_links_cells(exploded_file_address)
        df.write_csv(processed_file_path)
        return processed_file_path

    def _find_links_cells(self, exploded_file_address):
        """
        Finds the links in the DataFrame and assigns them to the GeoLoader.
        """
        raw_df = pl.read_csv(exploded_file_address)
        if raw_df.is_empty():
            raise ValueError("DataFrame is empty. Cannot find links.")
        length = raw_df.shape[0]
        points = [
            POINT(row["lon"], row["lat"])
            for row in tqdm(raw_df.iter_rows(named=True), total=length, desc="Creating points")
        ]
        batch_size = 50000
        closests_links_cells = []

        with Pool(processes=int(cpu_count() / 2)) as pool:
            for batch in tqdm(
                chunked(points, batch_size),
                total=(len(points) // batch_size) + 1,
                desc="Finding closest cells and links"
            ):
                results = pool.map(self.geo_loader.find_closest_link_and_cell, batch)
                closests_links_cells.extend(results)
        link_ids = []
        link_distances = []
        cell_ids = []
        cell_distances = []
        for (link, link_distance, cell, cell_distance) in closests_links_cells:
            if not isinstance(link_distance, Units.Quantity):
                raise ValueError("Link distance is not a valid Units.M object.")
            if not isinstance(cell_distance, Units.Quantity):
                raise ValueError("Cell distance is not a valid Units.M object.")
            link_ids.append(link.link_id)
            link_distances.append(link_distance.to(Units.M).value)
            cell_ids.append(cell.cell_id)
            cell_distances.append(cell_distance.to(Units.M).value)

        raw_df = raw_df.with_columns([
            pl.Series("link_id", link_ids),
            pl.Series("distance_from_link", link_distances),
            pl.Series("cell_id", cell_ids),
            pl.Series("distance_from_cell", cell_distances)
        ])
        return raw_df

    def _get_vehicle_on_corridor_df(self, with_link_cell_address, location, date, time):
        """
        Filters the DataFrame to include only vehicles on the corridor.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            "_vehicle_on_corridor_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address
        wlc_df = pl.read_csv(with_link_cell_address)
        wlc_df = wlc_df.filter(pl.col("distance_from_link") < self.line_threshold)
        # Nearest-link matching also assigns points just before the first node
        # (vehicles waiting at the first intersection) and just past the last
        # node to the end links. They are not on the corridor.
        outside = self.geo_loader.outside_corridor_ends(
            wlc_df["link_id"].to_numpy(), wlc_df["lon"].to_numpy(), wlc_df["lat"].to_numpy())
        wlc_df = wlc_df.filter(~pl.Series(outside))
        wlc_df.write_csv(file_address)
        return file_address

    def _fully_process_vehicles(self, vehicle_on_corridor, location, date, time):
        """
        Removes vehicles that are on minor roads from the DataFrame.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            "_fully_process_vehicles_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address

        wlc_df = pl.read_csv(vehicle_on_corridor)
        groups = wlc_df.group_by("track_id")
        removed_ids = []
        length = wlc_df["track_id"].n_unique()
        for name, group in tqdm(groups, total=length, desc="Removing vehicles on minor roads"):
            if len(group) > 1:
                lon = group["lon"].to_numpy()
                lat = group["lat"].to_numpy()
                reg = LinearRegression()
                reg.fit(lon.reshape(-1, 1), lat)
                if reg.coef_[0] > 0.5:
                    removed_ids.append(name[0] if isinstance(name, (list, tuple)) else name)
        groups = wlc_df.group_by("link_id").agg(
            track_id=pl.col("track_id").unique().alias("track_id")
        )
        intersection = set.intersection(*[set(list_of_vehicle) for list_of_vehicle in groups["track_id"]])
        
        # remove the vehicles that are in the first frame
        min_time = wlc_df["trajectory_time"].min()
        first_frame_veh = wlc_df.filter(pl.col("trajectory_time") == min_time)["track_id"].unique()


        wlc_df = wlc_df.filter(~pl.col("track_id").is_in(removed_ids))
        wlc_df = wlc_df.filter(
            pl.col("track_id").is_in(intersection)
        )
        wlc_df = wlc_df.filter(
            ~pl.col("track_id").is_in(first_frame_veh)
        )
        wlc_df.write_csv(file_address)
        return file_address

    def get_density_entry_exit_df(self, wlc_df):
        # nbbi: Needs test.
        """
        Computes vehicle entry, exit, and density statistics for each cell and time interval
        from a processed trajectory CSV file.

        This method reads a CSV file containing vehicle trajectory data, groups the data by
        link, cell, and time, and calculates:
          - The list of vehicle IDs present in each cell at each time interval.
          - The number of vehicles entering and exiting each cell at each time interval.
          - The number of vehicles present ("on_cell") in each cell at each time interval.
          - The normalized density of vehicles in each cell, based on geometric information.

        Missing timestamps for each (link_id, cell_id) group are filled to ensure continuity.
        Entry and exit events are determined by comparing vehicle lists between consecutive
        time intervals.

        Args:
            fully_processed_file_address (str): Path to the CSV file containing fully processed
            trajectory data.

        Returns:
            pl.DataFrame: A DataFrame containing the following columns:
                - link_id: The ID of the link.
                - cell_id: The ID of the cell.
                - trajectory_time: The time interval.
                - vehicle_ids: List of vehicle IDs present in the cell at the time.
                - entry_count: Number of vehicles entering the cell.
                - exit_count: Number of vehicles exiting the cell.
                - on_cell: Number of vehicles present in the cell.
                - density: Normalized density of vehicles in the cell.
                
        Note:
            Requires `self.time_interval` and `self.geo_loader` to be defined in the class.
            Assumes the existence of a `fill_missing_timestamps` function and that
            `self.geo_loader.links` provides geometric information for normalization.
        """
        # nbbi: Needs test.
        if isinstance(wlc_df, (str, os.PathLike)):
            wlc_df = pl.read_csv(wlc_df)
        min_time = wlc_df["trajectory_time"].min()
        max_time = wlc_df["trajectory_time"].max()
        counts = wlc_df.group_by(["link_id", "cell_id", "trajectory_time"]).agg([
            pl.col("track_id").alias("vehicle_ids")
        ])
        counts = counts.sort(["link_id", "cell_id", "trajectory_time"])
        
        complete_counts = pl.DataFrame({})
        groups = counts.group_by(["link_id", "cell_id"])
        num_groups = wlc_df.select(["link_id", "cell_id"]).unique().height
        # for _, group in tqdm(groups, total=num_groups, desc="Calculating density"):
            
        for _, group in tqdm(groups, total=num_groups, desc="Calculating density"):
            link_id = group["link_id"].unique()[0]
            cell_id = group["cell_id"].unique()[0]
            # Printing type of trajectory_time
            # Get previous list of vehicles
            group = group.with_columns([
                pl.col("vehicle_ids").shift(1).alias("prev_vehicles"),
                pl.col("vehicle_ids").shift(-1).alias("next_vehicles")
            ])
            # Fill null with []
            group = group.with_columns([
                
                pl.col("prev_vehicles").fill_null([]),  # sets default to empty list
                pl.col("next_vehicles").fill_null([])  # sets default to empty list
            ])
            
            # Make the prev and next vehicles set instead of list
            group = group.with_columns([
                pl.struct(["vehicle_ids", "prev_vehicles"])
                .map_elements(lambda s: list(set(s["vehicle_ids"]) - set(s["prev_vehicles"])),
                              return_dtype=pl.List(pl.Int64))
                .alias("entries"),

                pl.struct(["vehicle_ids", "next_vehicles"])
                .map_elements(lambda s: list(set(s["vehicle_ids"]) - set(s["next_vehicles"])),
                              return_dtype=pl.List(pl.Int64))
                .alias("exits")
            ])
            group = group.with_columns([
                pl.col("entries").list.len().alias("entry_count"),
                pl.col("exits").list.len().alias("exit_count"),
                pl.col("vehicle_ids").list.len().alias("on_cell"),
            ])

            group = group.select([
                pl.col("link_id"),
                pl.col("cell_id"),
                pl.col("trajectory_time"),
                pl.col("entry_count"),
                pl.col("exit_count"),
                pl.col("on_cell"),
            ])
            filled_group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time,
                max_time
            )
            filled_group = filled_group.with_columns([
                pl.col("link_id").fill_null(link_id),
                pl.col("cell_id").fill_null(cell_id),
                pl.col("on_cell").fill_null(0),
                pl.col("entry_count").fill_null(0),
                pl.col("exit_count").fill_null(0),
            ])


            filled_group = filled_group.with_columns([
                (
                    pl.col("on_cell") / 
                    self.geo_loader.links[link_id].get_cell_length(cell_id).value
                ).alias("density")
            ])
            
            complete_counts = pl.concat([complete_counts, filled_group])
        
        # Initialize containers
        padded_groups = []
        all_missing_rows = []

        # Group
        groups = complete_counts.group_by(["trajectory_time", "link_id"])
        num_groups = complete_counts.select(["trajectory_time", "link_id"]).unique().height

        # Iterate, but don't concat yet
        for name, group in tqdm(groups, total=num_groups, desc="Padding DataFrame"):
            trajectory_time, link_id = name
            cell_ids = self.geo_loader.links[link_id].cells
            present_cell_ids = set(group["cell_id"].to_list())
            
            for cell_id in cell_ids.keys():
                if cell_id not in present_cell_ids:
                    all_missing_rows.append({
                        "trajectory_time": trajectory_time,
                        "link_id": link_id,
                        "cell_id": int(cell_id),
                        "entry_count": 0,
                        "exit_count": 0,
                        "on_cell": 0,
                        "density": 0.0
                    })
            
            padded_groups.append(group)

        # Build the missing DataFrame once
        if all_missing_rows:
            missing_df = pl.DataFrame(all_missing_rows).cast(dict(group.schema.items()))
            padded_groups.append(missing_df)

        # Combine everything at once
        padded_df = pl.concat(padded_groups, rechunk=True)
        return padded_df

    def _write_density_entry_exit_df(self, fully_processed_file_address, location, date, time):
        """
        The fully addressed file is the one that has been exploded, processed, and filtered
        which refers to the file address _fully_process_vehicles returned.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time)
            + "_density_entry_exit_" + self.geo_loader.get_hash_str() + ".csv"
        )
        print(f"Writing density entry exit file to {file_address}")
        if os.path.isfile(file_address):
            return file_address
        wlc_df = pl.read_csv(fully_processed_file_address)
        complete_counts = self.get_density_entry_exit_df(wlc_df)
        complete_counts.write_csv(file_address)
        # logger.debug(f"Density DataFrame saved to {file_address}")
        return file_address

    def get_exit_cell(self, location, date, time):
        """
        Returns the outflow cell for each link.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            "_cell_exit_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address
        density_entry_exit_files = self.density_exit_entry_files_dict[(location, date, time)]
        if not os.path.isfile(density_entry_exit_files):
            raise FileNotFoundError(
                f"Density entry exit file not found for {location}, {date}, {time}"
            )
        df = pl.read_csv(density_entry_exit_files)
        if not isinstance(df, pl.DataFrame):
            raise TypeError("Expected a DataFrame")
        output_data = {}
        for row in df.iter_rows(named=True):
            link_id = row["link_id"]
            cell_id = row["cell_id"]
            exit_value = row["exit_count"]
            trajectory_time = row["trajectory_time"]
            if not isinstance(trajectory_time, float):
                trajectory_time = float(trajectory_time)
            trajectory_time = round(trajectory_time, 2)
            
            if link_id not in output_data:
                output_data[link_id] = {}
            if trajectory_time not in output_data[link_id]:
                output_data[link_id][trajectory_time] = {}
            output_data[link_id][trajectory_time][cell_id] = exit_value
            
        with open(file_address, "w") as f:
            json.dump(output_data, f, indent=4)
        
        return file_address

    def get_exit_link(self, location, date, time):
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            "_link_exit_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address
        
        cell_exit_file_address = self.get_exit_cell(location, date, time)
        if not isinstance(cell_exit_file_address, str):
            raise Exception("cell_exit_file_address should be a string")
        with open(cell_exit_file_address, "r") as f:
            cell_exit_data = json.load(f)
        
        output_data = {}
        for link_id, times in cell_exit_data.items():
            for time, cells in times.items():
                if link_id not in output_data:
                    output_data[link_id] = {}
                if time not in output_data[link_id]:
                    output_data[link_id][time] = 0
                for _, exit_value in cells.items():
                    output_data[link_id][time] += exit_value

        with open(file_address, "w") as f:
            json.dump(output_data, f, indent=4)
        
        return file_address
    

        
        

    
    def is_vehicle_passed_traffic_light(
        self,
        vehicle_loc: POINT,
        traffic_light_loc: POINT,
    ):
        """
        Determines if a vehicle has passed the specified traffic light location.

        Args:
            vehicle_loc (POINT): The location of the vehicle.
            traffic_light_loc (POINT): The location of the traffic light.

        Returns:
            bool: True if the vehicle has passed the traffic light, False otherwise.
        """
        # This should the vector pointing from the traffic light to the vehicle
        dx = vehicle_loc.x - traffic_light_loc.x
        dy = vehicle_loc.y - traffic_light_loc.y
        rad = atan2(dy, dx)
        theta_deg = (degrees(rad) + 360) % 360  # normalize to [0, 360)
        if 90 <= theta_deg < 180:
            return False
        return True

    @staticmethod
    def approach_link(start_link_id):
        """Return the link controlled by the intersection at the start of ``start_link_id``.

        Links run from intersection k to intersection k + 1, so the signal
        observed near the start of link k governs departures from link k - 1,
        the link that ends at that intersection.
        """
        return start_link_id - 1

    def _get_traffic_light_status(self, fully_processed_file_address, location, date, time):
        """
        Returns the traffic light status for the specified location, date, and time.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_traffic_light_status_{self.SIGNAL_CACHE_VERSION}_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address

        # Traffic light locations
        wlc_df = pl.read_csv(fully_processed_file_address)

        points = [
            POINT(row["lon"], row["lat"])
            for row in tqdm(
            wlc_df.iter_rows(named=True),
            total=wlc_df.shape[0],
            desc="Creating points"
            )
        ]
        batch_size = 50000
        closest_locations = []
        with Pool(processes=int(cpu_count() / 2)) as pool:
            for batch in tqdm(
                chunked(points, batch_size),
                total=(len(points) // batch_size) + 1,
                desc="Finding closest traffic lights"
            ):
                results = pool.map(self.geo_loader.find_closest_location, batch)
                closest_locations.extend(results)
        links_id = []
        loc_distances = []
        for (link, loc_distance) in closest_locations:
            if not isinstance(loc_distance, Units.Quantity):
                raise ValueError("Link distance is not a valid Units.M object.")

            links_id.append(self.approach_link(link.link_id))
            loc_distances.append(loc_distance.to(Units.M).value)

        wlc_df = wlc_df.with_columns([
            pl.Series("loc_link_id", links_id),
            pl.Series("distance_from_loc_link", loc_distances)
        ])
        # We'll use the same distance threshold as the one we used
        # to find the vehicles on the corridor: self.line_threshold.
        # Vehicles near the first intersection approach from outside the
        # corridor, so their state controls no modelled link.
        wlc_df = wlc_df.filter(
            (pl.col("distance_from_loc_link") < self.line_threshold) & (pl.col("loc_link_id") >= 1)
        )
        if getattr(self, "signal_rule", "approach") == "approach":
            # Only vehicles on the controlled link, upstream of its stop line.
            wlc_df = wlc_df.filter(pl.col("link_id") == pl.col("loc_link_id"))
        wlc_df = wlc_df.sort(["link_id", "cell_id", "trajectory_time"])
        groups = wlc_df.group_by(["loc_link_id", "trajectory_time"]).agg([
            pl.col("speed").mean().alias("all_veh_avg_speed")
        ])
        completed_groups = pl.DataFrame({})
        groups = groups.group_by(["loc_link_id"])
        num_groups = wlc_df.select(["loc_link_id"]).unique().height
        min_time = wlc_df["trajectory_time"].min()
        max_time = wlc_df["trajectory_time"].max()

        for link_id, group in tqdm(groups, total=num_groups, desc="Extending the traffic data"):
            link_id = link_id[0] if isinstance(link_id, (list, tuple)) else link_id
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.with_columns(
                pl.col("all_veh_avg_speed")
            )
            group = group.with_columns(
                pl.col("loc_link_id").fill_null(link_id)
            )
            completed_groups = pl.concat([completed_groups, group])
        completed_groups.write_csv(file_address)
        # logger.debug(f"Traffic light status DataFram000e00 saved to {file_address}")
        return file_address

    def _get_processed_traffic_light_status(self, unprocessed_traffic_file, location, date, time):
        """
        Returns the traffic status for the specified location, date, and time.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_processed_traffic_light_status_{self.SIGNAL_CACHE_VERSION}_{self.traffic_light_speed_threshold:g}_" + self.geo_loader.get_hash_str() + ".csv"
        )

        if os.path.isfile(file_address):
            return file_address

        traffic_df = pl.read_csv(
            unprocessed_traffic_file,
            schema_overrides={"all_veh_avg_speed": pl.Float64},
        )
        traffic_df = traffic_df.with_columns([
            pl.when(pl.col("all_veh_avg_speed").is_null())
            .then(pl.lit(None, dtype=pl.Int64))
            .when(pl.col("all_veh_avg_speed") < self.traffic_light_speed_threshold)
            .then(0)
            .otherwise(1)
            .alias("traffic_light_status")
        ])
        min_time = traffic_df["trajectory_time"].min()
        max_time = traffic_df["trajectory_time"].max()
        completed_traffic_df = pl.DataFrame({})
        groups = traffic_df.group_by(["loc_link_id"])
        num_groups = traffic_df.select(["loc_link_id"]).unique().height
        for link_id, group in tqdm(
            groups,
            total=num_groups,
            desc="Extending the traffic light data"
        ):
            # logger.debug("link_id %s", link_id)
            link_id = link_id[0] if isinstance(link_id, (list, tuple)) else link_id
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.with_columns(
                pl.col("loc_link_id").fill_null(link_id)
            )
            completed_traffic_df = pl.concat([completed_traffic_df, group])
        completed_traffic_df = completed_traffic_df.select(["trajectory_time", "traffic_light_status", "loc_link_id"])
        completed_traffic_df.write_csv(file_address)
        return file_address

    def _get_test_df(self, file_location, location, date, time, what_test=""):
        """
        Returns a test DafsafsafsafsafsssstaFrame for the specified file location.

        Handles both CSV and Parquet files. Detects file format and handles list columns
        (for Parquet) gracefully.
        """
        file_ext = os.path.splitext(file_location)[1].lower()
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_test_df_{what_test}_" + self.geo_loader.get_hash_str() +
            (".parquet" if file_ext == ".parquet" else ".csv")
        )
        if os.path.isfile(file_address):
            return file_address

        # Read depending on input format
        if file_ext == ".parquet":
            df = pl.read_parquet(file_location)
            df[:self.test_row_numbers].write_parquet(file_address)
        else:
            try:
                df = pl.read_csv(file_location)
            except pl.exceptions.ComputeError:
                with open(file_location, "rb") as f:
                    raw_data = f.read()
                    detected_encoding = chardet.detect(raw_data)['encoding'] or "ISO-8859-1"
                df = pl.read_csv(file_location, encoding=detected_encoding)
            df[:self.test_row_numbers].write_csv(file_address)
        return file_address

    def get_traffic_light_status_dict(self, location, date, time):
        """
        Returns the traffic light status dictionary for the specified location, date, and time.
        """
        file_address = self.traffic_light_status_file_dict.get((location, date, time), None)
        if file_address is None:
            raise ValueError(f"File not found for {location}, {date}, {time}")

        df = pl.read_csv(
            file_address,
            schema_overrides={"traffic_light_status": pl.Int64},
        )
        tl_dict = {}
        for row in df.iter_rows(named=True):
            trajectory_time = round(row["trajectory_time"], 2)
            traffic_light_status = row["traffic_light_status"]
            loc_link_id = row["loc_link_id"]
            if loc_link_id not in tl_dict:
                tl_dict[loc_link_id] = {}
            tl_dict[loc_link_id][trajectory_time] = normalize_status(traffic_light_status)

        return tl_dict

    def get_occupancy_density_flow_entry_exit_dict(self, location, date, time, coi="on_cell"):
        # nbbi: Needs test
        """
        Returns the occupancy or density entry DataFrame for the specified location, date, and time.
        on_cell -> occupancy
        density -> density
        """
        file_address = self.density_exit_entry_files_dict.get((location, date, time), None)
        if file_address is None:
            raise ValueError(f"File not found for {location}, {date}, {time}")
        print(f"File  address: {file_address}")
        output_file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_{coi}_" + self.geo_loader.get_hash_str() +  "_" +
            self.params.get_hash_str(["dt"]) + ".json"
        )
        print(f"Output file address: {output_file_address}")
        if os.path.isfile(output_file_address):
            with open(output_file_address, "rb") as f:
                data = json.load(f)
            return (convert_keys_to_float(data["cell_vector_occupancy_or_density_dict"]),
            convert_keys_to_float(data["entries_dict"]),
            convert_keys_to_float(data["exits_dict"]))

        df = pl.read_csv(file_address)
        result = (
            df.sort(["link_id", "trajectory_time", "cell_id"])
            .group_by(["link_id", "trajectory_time"])
            .agg([
                pl.col(coi).alias(f"{coi}_vector")
            ])
        )
        cell_vector_occupancy_or_density_dict = {}
        for row in result.iter_rows(named=True):
            if row["link_id"] not in cell_vector_occupancy_or_density_dict:
                cell_vector_occupancy_or_density_dict[row["link_id"]] = {}
            cell_vector_occupancy_or_density_dict[row["link_id"]][
                round(row["trajectory_time"], 2)
            ] = row[f"{coi}_vector"]

        entries_dict = {}
        exits_dict = {}
        for row in df.iter_rows(named=True):
            if row["link_id"] not in entries_dict:
                entries_dict[row["link_id"]] = {}
            if row["link_id"] not in exits_dict:
                exits_dict[row["link_id"]] = {}
            if row["cell_id"] not in entries_dict[row["link_id"]]:
                entries_dict[row["link_id"]][row["cell_id"]] = {}
            if row["cell_id"] not in exits_dict[row["link_id"]]:
                exits_dict[row["link_id"]][row["cell_id"]] = {}

            entries_dict[row["link_id"]][row["cell_id"]][row["trajectory_time"]] = (
                row["entry_count"]
            )
            exits_dict[row["link_id"]][row["cell_id"]][row["trajectory_time"]] = row["exit_count"]
        # Save the data to a JSON file
        with open(output_file_address, "w") as f:
            json.dump({
                "cell_vector_occupancy_or_density_dict": cell_vector_occupancy_or_density_dict,
                "entries_dict": entries_dict,
                "exits_dict": exits_dict
            }, f, indent=4)
        # logger.debug(f"Occupancy or density DataFrame saved to {output_file_address}")
        return cell_vector_occupancy_or_density_dict, entries_dict, exits_dict

    def get_link_boundary_counts_file(self, fully_processed_file_address, location, date, time):
        """Arrivals to and departures from each link, counted from link membership.

        A vehicle arrives on link L at frame t when it is on L at t and was not
        on L at t - 0.04 s, and departs at frame t when it is on L at t and is
        not on L at t + 0.04 s. ``link_entry_count`` at t counts arrivals during
        (t - 0.04, t] and ``link_exit_count`` at t departures during
        [t, t + 0.04), the conventions of the cell counts, so on every link
        on_link(t) = arrivals up to t - departures before t. The first cell's
        entries and the last cell's exits are not link boundary counts: a
        vehicle assigned to the next link before it reaches the last cell (at
        the bend between links 4 and 5) never leaves the last cell.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_link_boundary_counts_{self.LINK_BOUNDARY_VERSION}_" + self.geo_loader.get_hash_str() + ".csv"
        )
        if os.path.isfile(file_address):
            return file_address
        counts = link_boundary_counts(pl.read_csv(fully_processed_file_address,
                                                  columns=["track_id", "trajectory_time", "link_id"]),
                                      list(self.geo_loader.links), self.time_interval)
        counts.write_csv(file_address)
        return file_address

    def _set_boundary_rates(self, rates, location, date, time, arrivals):
        """Replace the first (arrivals) or last (departures) cell's rate by the link's rate."""
        boundary_file = self.link_boundary_files_dict.get((location, date, time), None)
        if boundary_file is None:
            raise ValueError(f"Link boundary file not found for {location}, {date}, {time}")
        column = "link_entry_count" if arrivals else "link_exit_count"
        frame = pl.read_csv(boundary_file).sort(["link_id", "trajectory_time"])
        dt_seconds = self.params.dt.to(Units.S).value
        for (link_id,), group in frame.group_by(["link_id"], maintain_order=True):
            link_id = int(link_id)
            if link_id not in rates:
                continue
            cells = self.geo_loader.links[link_id].cells
            cell_id = min(cells) if arrivals else max(cells)
            times = np.round(group["trajectory_time"].to_numpy(), 2)
            cumulative = np.concatenate(([0], np.cumsum(group[column].to_numpy())))
            if arrivals:
                # Arrivals during (t, t+dt]: rows after t up to t+dt.
                ends = np.searchsorted(times, np.round(times + dt_seconds, 2), side="right")
                starts = np.arange(1, len(times) + 1)
            else:
                # Departures during [t, t+dt): rows from t up to t+dt-0.04.
                ends = np.searchsorted(times, np.round(times + dt_seconds, 2), side="left")
                starts = np.arange(len(times))
            for index, timestamp in enumerate(times):
                timestamp = float(timestamp)
                if timestamp in rates[link_id]:
                    rates[link_id][timestamp][cell_id] = (cumulative[ends[index]] - cumulative[starts[index]]) / dt_seconds

    def get_cummulative_counts_file(self, location, date, time):
        # nbbi: Needs test
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_cumulative_counts_{self.BOUNDARY_CACHE_VERSION}_" + self.params.get_hash_str(["dt", "free_flow_speed"]) + "_" +
            self.geo_loader.get_hash_str() + ".csv"
        )
        
        if os.path.isfile(file_address):
            return file_address

        boundary_file = self.link_boundary_files_dict.get((location, date, time), None)
        if boundary_file is None:
            raise ValueError(
                f"Link boundary file not found for {location}, {date}, {time}, "
                "for processing cumulative count"
            )

        cumulative_counts_df = (
            pl.read_csv(boundary_file)
            .select(
                "link_id",
                pl.col("trajectory_time").round(2),
                pl.col("link_entry_count").alias("link_entry"),
                pl.col("link_exit_count").alias("link_exit"),
                pl.col("on_link").alias("current_number_of_vehicles"),
            )
        )
        groups = cumulative_counts_df.group_by("link_id")
        group_length = cumulative_counts_df["link_id"].n_unique()
        min_time = cumulative_counts_df["trajectory_time"].min()
        max_time = cumulative_counts_df["trajectory_time"].max()
        cumulative_cumulative_counts_df = pl.DataFrame({})
        for link_id, group in tqdm(groups, total=group_length, desc="Extending the cumulative counts"):
            link_id = link_id[0] if isinstance(link_id, (list, tuple)) else link_id
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.with_columns(
                pl.col("link_entry").fill_null(0.0),
                pl.col("link_exit").fill_null(0.0),
                pl.col("link_id").fill_null(link_id),
                pl.col("current_number_of_vehicles").fill_null(0.0)
            )
            group = group.sort(["trajectory_time"])
            group = group.with_columns([
                pl.col("link_entry").cum_sum().alias("cumulative_link_entry"),
                # link_exit at t describes departures during [t, t+0.04).
                # Align N_down(t) with occupancy and N_up(t) at time t.
                pl.col("link_exit").shift(1).fill_null(0).cum_sum().alias("cumulative_link_exit")
            ])
            
            cumulative_cumulative_counts_df = pl.concat(
                [cumulative_cumulative_counts_df, group]
            )
        cumulative_cumulative_counts_df = cumulative_cumulative_counts_df.select([
            "link_id",
            "trajectory_time",
            "cumulative_link_entry",
            "cumulative_link_exit",
            "link_entry",
            "link_exit",
            "current_number_of_vehicles"
        ])
        cumulative_cumulative_counts_df = cumulative_cumulative_counts_df.with_columns([
            pl.col("trajectory_time").round(2)
        ])
        cumulative_cumulative_counts_df.write_csv(file_address)
        return file_address
    
    def get_cell_cummulative_counts_file(self, location, date, time):
        # nbbi: Needs test
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            "_cell_cumulative_counts_" + "_" + self.params.get_hash_str(["dt", "free_flow_speed", "jam_density_link"]) + "_" +
            self.geo_loader.get_hash_str() + ".csv"
        )
        
        if os.path.isfile(file_address):
            with open(file_address, "r") as f:
                return convert_keys_to_float(json.load(f))

        occupanct_exit_entry_df = self.density_exit_entry_files_dict.get(
            (location, date, time), None
        )
        
        if occupanct_exit_entry_df is None:
            raise ValueError(
                f"File not found for {location}, {date}, {time}, "
                "for processing cumulative count"
            )

        occupancy_exit_entry_df = pl.read_csv(occupanct_exit_entry_df)
        df = occupancy_exit_entry_df.sort(["link_id", "cell_id", "trajectory_time"])
        cum_entry_counts = {}
        groups= df.group_by(["link_id", "cell_id"])
        groups_length = df.select(["link_id", "cell_id"]).unique().height
        min_time = occupancy_exit_entry_df["trajectory_time"].min()
        max_time = occupancy_exit_entry_df["trajectory_time"].max()
        for (link_id, cell_id), group in tqdm(groups, desc="Getting cell cummulative counts", total=groups_length):
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.sort("trajectory_time")
            times = group["trajectory_time"].to_numpy()
            counts = group["entry_count"].to_numpy()
            exit_counts = group["exit_count"].to_numpy()
            # TODO: we should extend for those times that might not exist here
            
            cumsum = counts.cumsum()
            exit_cumsum = exit_counts.cumsum()
            if link_id not in cum_entry_counts:
                cum_entry_counts[link_id] = {}
            for index, time in enumerate(times):
                if time not in cum_entry_counts[link_id]:
                    cum_entry_counts[link_id][time] = {}
                cum_entry_counts[link_id][time][cell_id] = {"cum_entry" : int(cumsum[index]), "cum_exit": int(exit_cumsum[index])}
        
        with open(file_address, "w") as f:
            json.dump(cum_entry_counts, f, indent=4)
        return convert_keys_to_float(cum_entry_counts)
            

    def activate_tl_status_dict(self, location, date, time):
        """
        Returns the traffic light status dictionary for the specified location, date, and time.
        """
        self.traffic_light_status_dict = self.get_traffic_light_status_dict(location, date, time)

    def activate_occupancy_density_entry_exit_dict(self, location, date, time, coi="on_cell"):
        """
        Returns the density entry DataFrame for the specified location, date, and time.
        """
        self.cell_vector_occupancy_or_density_dict, self.cell_entries_dict, self.cell_exits_dict = (
            self.get_occupancy_density_flow_entry_exit_dict(location, date, time, coi)
        )
    


    def tl_status(self, time, link_id):
        """
        Returns the traffic light status for the specified time and link ID.
        """
        return self.traffic_light_status_dict.get(link_id, {}).get(time)

    def get_link_density(self, time, link_id):
        """
        Returns the density for the specified time and link ID.
        """
        return self.cell_vector_occupancy_or_density_dict[link_id][time]

    def get_cell_entry(self, time, link_id, cell_id):
        """
        Returns the entry count for the specified time, link ID, and cell ID.
        """
        return self.cell_entries_dict[link_id][cell_id][time]

    def get_cell_exit(self, time, link_id, cell_id):
        """
        Returns the exit count for the specified time, link ID, and cell ID.
        """
        return self.cell_exits_dict[link_id][cell_id][time]

    def is_tl(self, link_id):
        """
        Returns True if the specified link ID has a traffic light, False otherwise.
        Uses the traffic-light flag on the corresponding geometric link.
        """
        return self.geo_loader.is_tl(link_id)

    def get_first_cell_inflow_dict(self, location, date, time):
        """
        Returns the first self inflow for the specified location, date, and time.
        """
        file_address = self.density_exit_entry_files_dict.get((location, date, time), None)
        if file_address is None:
            raise ValueError(f"File not found for {location}, {date}, {time}")
        output_file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_first_cell_inflow_{self.TASK_SCHEMA_VERSION}_" + self.params.get_hash_str(["dt"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )

        if os.path.isfile(output_file_address):
            with open(output_file_address, "r", encoding="utf-8") as f:
                first_cell_inflow_dict = json.load(f)
            return convert_keys_to_float(first_cell_inflow_dict)

        df = pl.read_csv(file_address)
        df = df.sort(["link_id", "trajectory_time"])
        first_cell_inflow_dict = {}
        groups = df.group_by("link_id", "cell_id")
        num_groups = df.select(["link_id", "cell_id"]).unique().height

        for name, group in tqdm(groups, total=num_groups, desc="Finding first cell inflow"):
            
            link_id = name[0] if isinstance(name, (list, tuple)) else name
            cell_id = name[1] if isinstance(name, (list, tuple)) else name
            if isinstance(link_id, (str, float)):
                link_id = int(link_id)
            if link_id not in first_cell_inflow_dict:
                first_cell_inflow_dict[link_id] = {}
            sorted_group = group.sort("trajectory_time")
            trajectory_times = np.round(sorted_group["trajectory_time"].to_numpy(), 2)
            cumulative = np.concatenate(([0], np.cumsum(sorted_group["entry_count"].to_numpy())))
            dt_seconds = self.params.dt.to(Units.S).value
            # entry_count at t describes arrivals during (t-0.04, t].
            # The model inflow over (t, t+dt] excludes the current row.
            end_indices = np.searchsorted(trajectory_times, np.round(trajectory_times + dt_seconds, 2), side="right")
            for index, trajectory_time in enumerate(trajectory_times):
                timestamp = float(trajectory_time)
                first_cell_inflow_dict[link_id].setdefault(timestamp, {})[cell_id] = (
                    (cumulative[end_indices[index]] - cumulative[index + 1]) / dt_seconds
                )

        # The first cell's value is the link's arrival rate, counted when a
        # vehicle's link changes, so a vehicle assigned to a later cell on its
        # first frame on the link is still counted.
        self._set_boundary_rates(first_cell_inflow_dict, location, date, time, arrivals=True)
        with open(output_file_address, "w", encoding="utf-8") as f:
            json.dump(first_cell_inflow_dict, f, indent=4)
            

        return first_cell_inflow_dict
    
    def get_cell_outflow_dict(self, location, date, time):
        """
        Returns the cell outflow for the specified location, date, and time.
        """
        file_address = self.density_exit_entry_files_dict.get((location, date, time), None)
        if file_address is None:
            raise ValueError(f"File not found for {location}, {date}, {time}")
        output_file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_first_cell_outflow_{self.TASK_SCHEMA_VERSION}_" + self.params.get_hash_str(["dt"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )

        if os.path.isfile(output_file_address):
            with open(output_file_address, "r", encoding="utf-8") as f:
                first_cell_inflow_dict = json.load(f)
            return convert_keys_to_float(first_cell_inflow_dict)

        df = pl.read_csv(file_address)
        df = df.sort(["link_id", "trajectory_time"])
        first_cell_inflow_dict = {}
        groups = df.group_by("link_id", "cell_id")
        num_groups = df.select(["link_id", "cell_id"]).unique().height

        for name, group in tqdm(groups, total=num_groups, desc="Finding first cell inflow"):
            
            link_id = name[0] if isinstance(name, (list, tuple)) else name
            cell_id = name[1] if isinstance(name, (list, tuple)) else name
            if isinstance(link_id, (str, float)):
                link_id = int(link_id)
            if link_id not in first_cell_inflow_dict:
                first_cell_inflow_dict[link_id] = {}
            sorted_group = group.sort("trajectory_time")
            trajectory_times = np.round(sorted_group["trajectory_time"].to_numpy(), 2)
            cumulative = np.concatenate(([0], np.cumsum(sorted_group["exit_count"].to_numpy())))
            dt_seconds = self.params.dt.to(Units.S).value
            end_indices = np.searchsorted(trajectory_times, np.round(trajectory_times + dt_seconds, 2), side="left")
            for index, trajectory_time in enumerate(trajectory_times):
                timestamp = float(trajectory_time)
                first_cell_inflow_dict[link_id].setdefault(timestamp, {})[cell_id] = (
                    (cumulative[end_indices[index]] - cumulative[index]) / dt_seconds
                )

        # The last cell's value is the link's departure rate, counted when a
        # vehicle's link changes: a vehicle assigned to the next link before it
        # reaches the last cell never leaves that cell but does leave the link.
        self._set_boundary_rates(first_cell_inflow_dict, location, date, time, arrivals=False)
        with open(output_file_address, "w", encoding="utf-8") as f:
            json.dump(first_cell_inflow_dict, f, indent=4)
            

        return first_cell_inflow_dict
    
    def get_cumulative_count_point_queue_spatial_queue(self, location, date, time):
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        # nbbi: Needs test
        cumulative_counts_file = self.link_cumulative_counts_file.get((location, date, time), None)
        if not isinstance(cumulative_counts_file, str):
            raise ValueError(f"File not found for {location}, {date}, {time}")
        
        output_file_address = (
            self.params.cache_dir + "/" +
            self._get_filename(location, date, time) +
            f"_cumulative_count_dt_ffs_link_length_{self.BOUNDARY_CACHE_VERSION}_" +
            self.params.get_hash_str(["dt", "free_flow_speed"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )
        if os.path.isfile(output_file_address):
            with open(output_file_address, "r", encoding="utf-8") as f:
                cumulative_counts_dict = json.load(f)
                
            return convert_keys_to_float(cumulative_counts_dict)

        cumulative_counts_df = pl.read_csv(cumulative_counts_file)
        cumulative_counts_df = self.get_cummulative_counts_based_on_t(
            cumulative_counts_df,
            link_based_t={
                link.link_id: self.params.dt - (link.get_length() / self.params.free_flow_speed) 
                for link_id, link in self.geo_loader.links.items()
            }
        )
        cumulative_counts_dict = {}
        """
        "link_id": [],
            "target_time": [],
            "cummulative_count_upstream_offset": [],
            "trajectory_time": [],
            "cummulative_count_downstream": [],
            "cummulative_count_upstream": [],
            "entry_count": [],
            "current_number_of_vehicles": []
        """
        for row in cumulative_counts_df.iter_rows(named=True):
            if row["link_id"] not in cumulative_counts_dict:
                cumulative_counts_dict[row["link_id"]] = {}
            if row["trajectory_time"] not in cumulative_counts_dict[row["link_id"]]:
                cumulative_counts_dict[row["link_id"]][row["trajectory_time"]] = {}
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["target_time"] = row["target_time"]
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["cummulative_count_upstream_offset"] = row["cummulative_count_upstream_offset"]
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["cummulative_count_downstream"] = row["cummulative_count_downstream"]
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["cummulative_count_upstream"] = row["cummulative_count_upstream"]
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["entry_count"] = row["entry_count"]
            cumulative_counts_dict[row["link_id"]][row["trajectory_time"]]["current_number_of_vehicles"] = row["current_number_of_vehicles"]




        # Convert keys to float
        with open(output_file_address, "w", encoding="utf-8") as f:
            json.dump(cumulative_counts_dict, f, indent=4)
        
        return cumulative_counts_dict
    def _get_cumulative_count_ltm_for_multiprocessing(self, args):
        """
        For multiprocessing LTM.

        Required arguments: x, time, link_id, cell_id, link_length
        """
        # Requires: x, time, link_id, cell_id, link_length
        for arg in ["x", "time", "link_id", "cell_id", "link_length"]:
            if arg not in args:
                raise ValueError(f"Missing argument: {arg}")
        x = args["x"]
        time = args["time"]
        link_id = args["link_id"]
        cell_id = args["cell_id"]
        link_length = args["link_length"]
        
        if self.ltm_epsilon is None:
            raise ValueError("LTM epsilon is not set.")
        if self.temp_df is None:
            raise ValueError("Temp DataFrame is not set.")
        time_units = time * Units.S
        x = x * Units.M
        epsilon_x = self.ltm_epsilon * Units.M
        epsilon_t = self.ltm_epsilon * Units.S
        link_length = link_length * Units.M
        # freeflow with epsilon location
        target_time_freeflow_with_eps_x = time_units + self.params.dt - ((x+epsilon_x)/self.params.free_flow_speed)
        upstream_value_freeflow_with_eps_x, downstream_value_freeflow_with_eps_x = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_freeflow_with_eps_x
        )
        # freeflow with epsilon horizon
        target_value_freeflow_with_eps_t = time_units + (self.params.dt + epsilon_t) - (x / self.params.free_flow_speed)
        upstream_value_freeflow_with_eps_t, downstream_value_freeflow_with_eps_t = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_value_freeflow_with_eps_t
        )

        target_time_freeflow = (time_units + self.params.dt - (x / self.params.free_flow_speed))
        upstream_value_freeflow, downstream_value_freeflow = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_freeflow
        )

        # freeflow without epsilon
        target_time_freeflow = (time_units + self.params.dt - (x / self.params.free_flow_speed))
        upstream_value_freeflow, downstream_value_freeflow = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_freeflow
        )
        

        # wave with epsilon location
        target_time_wavespeed_with_eps_x = (self.params.wave_speed * self.params.dt + (x+epsilon_x) - link_length) / self.params.wave_speed
        upstream_value_wavespeed_with_eps_x, downstream_value_wavespeed_with_eps_x = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_wavespeed_with_eps_x
        )
        # wave with epsilon horizon
        target_time_wavespeed_with_eps_t = (self.params.wave_speed * (self.params.dt + epsilon_t) + (x) - link_length) / self.params.wave_speed
        upstream_value_wavespeed_with_eps_t, downstream_value_wavespeed_with_eps_t = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_wavespeed_with_eps_t
        )
        # wave without epsilon
        target_time_wavespeed = (self.params.wave_speed * self.params.dt + (x) - link_length) / self.params.wave_speed
        upstream_value_wavespeed, downstream_value_wavespeed = self.get_cummulative_counts(
            self.temp_df[link_id],
            target_time_wavespeed
        )
        return {
            "upstream_value_freeflow_with_eps_x": upstream_value_freeflow_with_eps_x,
            "downstream_value_freeflow_with_eps_x": downstream_value_freeflow_with_eps_x,
            "upstream_value_freeflow_with_eps_t": upstream_value_freeflow_with_eps_t,
            "downstream_value_freeflow_with_eps_t": downstream_value_freeflow_with_eps_t,
            "upstream_value_freeflow": upstream_value_freeflow,
            "downstream_value_freeflow": downstream_value_freeflow,

            "upstream_value_wavespeed_with_eps_x": upstream_value_wavespeed_with_eps_x,
            "downstream_value_wavespeed_with_eps_x": downstream_value_wavespeed_with_eps_x,
            "upstream_value_wavespeed_with_eps_t": upstream_value_wavespeed_with_eps_t,
            "downstream_value_wavespeed_with_eps_t": downstream_value_wavespeed_with_eps_t,
            "upstream_value_wavespeed": upstream_value_wavespeed,
            "downstream_value_wavespeed": downstream_value_wavespeed,
            "cell_id": cell_id,
            "link_id": link_id,
            "trajectory_time": time,
            "x": x.to(Units.M).value,
            "target_time_freeflow": target_time_freeflow.to(Units.S).value,
            "target_time_freeflow_with_eps_x": target_time_freeflow_with_eps_x.to(Units.S).value,
            "target_time_freeflow_with_eps_t": target_value_freeflow_with_eps_t.to(Units.S).value,
            "target_time_wavespeed_with_eps_x": target_time_wavespeed_with_eps_x.to(Units.S).value,
            "target_time_wavespeed_with_eps_t": target_time_wavespeed_with_eps_t.to(Units.S).value,
            "target_time_wavespeed": target_time_wavespeed.to(Units.S).value,
            "link_length": link_length.to(Units.M).value
            
        }
    
    def _cumulative_count_ltm_list_to_dict(self, cumulative_counts_result_list):
        

        cumulative_counts_dict = {}
        for result in cumulative_counts_result_list:
            if result["link_id"] not in cumulative_counts_dict:
                cumulative_counts_dict[result["link_id"]] = {}
            if result["trajectory_time"] not in cumulative_counts_dict[result["link_id"]]:
                cumulative_counts_dict[result["link_id"]][result["trajectory_time"]] = {}
            if result["cell_id"] not in cumulative_counts_dict[result["link_id"]][result["trajectory_time"]]:
                cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]] = {}
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["x"] = result["x"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["link_length"] = result["link_length"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_freeflow_with_eps_x"] = result["upstream_value_freeflow_with_eps_x"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_freeflow_with_eps_x"] = result["downstream_value_freeflow_with_eps_x"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_freeflow_with_eps_t"] = result["upstream_value_freeflow_with_eps_t"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_freeflow_with_eps_t"] = result["downstream_value_freeflow_with_eps_t"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_freeflow"] = result["upstream_value_freeflow"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_freeflow"] = result["downstream_value_freeflow"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_wavespeed_with_eps_x"] = result["upstream_value_wavespeed_with_eps_x"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_wavespeed_with_eps_x"] = result["downstream_value_wavespeed_with_eps_x"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_wavespeed_with_eps_t"] = result["upstream_value_wavespeed_with_eps_t"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_wavespeed_with_eps_t"] = result["downstream_value_wavespeed_with_eps_t"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["upstream_value_wavespeed"] = result["upstream_value_wavespeed"]
            cumulative_counts_dict[result["link_id"]][result["trajectory_time"]][result["cell_id"]]["downstream_value_wavespeed"] = result["downstream_value_wavespeed"]
            
        return cumulative_counts_dict

    def get_cumulative_count_ltm(self, location, date, time, time_epsilon = 5 * Units.S, x_epsilon= 5 * Units.M):
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        # nbbi: Needs test
        # nbbi: This can be more time efficient
        
        output_file_address = (
            self.params.cache_dir + "/" +
            self._get_filename(location, date, time) +
            f"_cumulative_count_ltm_epsilon_" + self.params.get_hash_str(["dt", "free_flow_speed", "wave_speed", "jam_density_link"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )

        if os.path.isfile(output_file_address):
            with open(output_file_address, 'r') as f:
                results = convert_keys_to_float(json.load(f))
                return results

        
        cell_cummulative_counts_data = self.get_cell_cummulative_counts_file(location, date, time)
        

        occupanct_exit_entry_file_address = self.density_exit_entry_files_dict.get(
            (location, date, time), None
        )
        
        if occupanct_exit_entry_file_address is None:
            raise ValueError(
                f"File not found for {location}, {date}, {time}, "
                "for processing cumulative count"
            )

        occupancy_exit_entry_df = pl.read_csv(occupanct_exit_entry_file_address)
        groups = occupancy_exit_entry_df.group_by(
            ["link_id", "trajectory_time"]
        )
        group_length = occupancy_exit_entry_df.select(
            ["link_id", "trajectory_time"]
        ).unique().height
        results = {}
        for name, group in tqdm(groups, total=group_length, desc="Summing entries and exits"):
            # We are only interested in the first and last cell of each link
            link_id, trajectory_time = name[0], name[1]
            trajectory_time += self.params.dt.to(Units.S).value
            trajectory_time = round(float(str(trajectory_time)), 2)
            cells = list(self.geo_loader.links[link_id].cells.keys())
            number_of_cells = len(cells)
            link_length = self.geo_loader.links[link_id].get_length()
            if link_id not in results:
                results[link_id] = {}
            if trajectory_time not in results[link_id]:
                results[link_id][trajectory_time] = {}
            for row in group.iter_rows(named=True):
                cell_id = row["cell_id"]
                if self.geo_loader.links[link_id].cells[cell_id].get_length().to(Units.M).value < self.geo_loader.links[link_id].average_cell_length:
                    continue
                x = self.geo_loader.links[link_id].cells[cell_id].x_from_begining
                t_x_over_uf = trajectory_time - ((x/self.params.free_flow_speed).to(Units.S).value)
                t_linklength_minus_x_over_wave = trajectory_time - ((link_length-x)/self.params.wave_speed).to(Units.S).value
                
                # TODO Make sure if the time isl less than 0 the following values are zero
                link_cumsum_data = cell_cummulative_counts_data[link_id]
                times = list(link_cumsum_data.keys())
                index = np.searchsorted(times, t_x_over_uf, side="left")
                if index == 0:
                    N_t_x_over_uf_0 = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_t_x_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_t_x_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]

                index = np.searchsorted(times, t_linklength_minus_x_over_wave, side="left")
                if index == 0:
                    N_t_linklength_minus_x_over_wave_L = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_t_linklength_minus_x_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_t_linklength_minus_x_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_t_linklength_minus_x_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_t_linklength_minus_x_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value

            


                
                teps = trajectory_time + time_epsilon.to(Units.S).value
                # t_xeps_over_uf = trajectory_time - ((xeps/self.params.free_flow_speed).to(Units.S).value)
                teps_x_over_uf = teps - (x/self.params.free_flow_speed).to(Units.S).value
                teps_linklength_minus_x_over_wave = teps - ((link_length-x)/self.params.wave_speed).to(Units.S).value
                
                index = np.searchsorted(times, teps_x_over_uf, side="left")
                if index == 0:
                    N_teps_x_over_uf_0 = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_teps_x_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_teps_x_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]

                index = np.searchsorted(times, teps_linklength_minus_x_over_wave, side="left")
                if index == 0:
                    N_tpes_linklength_minus_x_over_wave_L = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_tpes_linklength_minus_x_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_tpes_linklength_minus_x_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_tpes_linklength_minus_x_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_tpes_linklength_minus_x_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value

                
                xeps = x + x_epsilon
                t_xeps_over_uf = trajectory_time - (xeps/self.params.free_flow_speed).to(Units.S).value
                t_linklength_minus_xeps_over_wave = trajectory_time - ((link_length-xeps)/self.params.wave_speed).to(Units.S).value


                index = np.searchsorted(times, t_xeps_over_uf, side="left")
                if index == 0:
                    N_t_xeps_over_uf_0 = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_t_xeps_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_t_xeps_over_uf_0 = cells_cumsum_data.get(1)["cum_entry"]

                index = np.searchsorted(times, t_linklength_minus_xeps_over_wave, side="left")
                if index == 0:
                    N_t_linklength_minus_xeps_over_wave_L = 0
                elif index >= len(times):
                    cells_cumsum_data = link_cumsum_data[times[len(times) - 1]]
                    N_t_linklength_minus_xeps_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_t_linklength_minus_xeps_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value
                else:
                    cells_cumsum_data = link_cumsum_data[times[index]]
                    N_t_linklength_minus_xeps_over_wave_L = cells_cumsum_data.get(number_of_cells)["cum_exit"]
                    N_t_linklength_minus_xeps_over_wave_L += (self.params.jam_density_link * (link_length - x)).to(1).value

                results[link_id][trajectory_time][cell_id] = {
                    "N_t_x_over_uf_0": N_t_x_over_uf_0,  
                    "N_t_linklength_minus_x_over_wave_L": N_t_linklength_minus_x_over_wave_L,
                    "N_teps_x_over_uf_0": N_teps_x_over_uf_0,
                    "N_tpes_linklength_minus_x_over_wave_L": N_tpes_linklength_minus_x_over_wave_L,
                    "N_t_xeps_over_uf_0": N_t_xeps_over_uf_0,
                    "N_t_linklength_minus_xeps_over_wave_L": N_t_linklength_minus_xeps_over_wave_L
                }

            captured_length = 0
            for cell_id in sorted(cells, key=lambda x: float(x)):
                if cell_id not in results[link_id][trajectory_time]:
                    results[link_id][trajectory_time][cell_id] = {
                        "N_t_x_over_uf_0": 0,
                        "N_t_linklength_minus_x_over_wave_L": 0,
                        "N_teps_x_over_uf_0": 0,
                        "N_tpes_linklength_minus_x_over_wave_L": 0,
                        "N_t_xeps_over_uf_0": 0,
                        "N_t_linklength_minus_xeps_over_wave_L": 0
                    }
                captured_length += self.geo_loader.links[link_id][cell_id].get_length()
                results[link_id][trajectory_time][cell_id]["x"] = captured_length.to(Units.M).value
                results[link_id][trajectory_time][cell_id]["eps_x"] = x_epsilon.to(Units.M).value
                results[link_id][trajectory_time][cell_id]["eps_t"] = time_epsilon.to(Units.S).value

        

                
                
                

        with open(output_file_address, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
        return convert_keys_to_float(results)

    def get_next_cell_exit_file(self, location, date, time):
        """
        Get the next cell exit for the specified location, date, and time.
        """
        output_file_address = (
            self.params.cache_dir + "/" +
            self._get_filename(location, date, time) +
            f"_next_cell_exit_{self.TASK_SCHEMA_VERSION}_" +
            self.params.get_hash_str(["dt"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )
        if os.path.isfile(output_file_address):
            return output_file_address
        
        density_entry_exit_files = self.density_exit_entry_files_dict[(location, date, time)]
        if not os.path.isfile(density_entry_exit_files):
            raise FileNotFoundError(
                f"Density entry exit file not found for {location}, {date}, {time}"
            )
        
        df = pl.read_csv(density_entry_exit_files)

        groups = df.group_by(["link_id", "cell_id"])
        ground_truth_occupancy = {}
        dt_seconds = self.params.dt.to(Units.S).value
        min_time = df["trajectory_time"].min()
        max_time = df["trajectory_time"].max()
        num_groups = df.select(["link_id", "cell_id"]).unique().height
        for name, group in tqdm(groups, desc="Finding next timestamp cell exit", total=num_groups):
            link_id, cell_id = name[0], name[1]
            if link_id not in ground_truth_occupancy:
                ground_truth_occupancy[link_id] = {}
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.with_columns(
                pl.col("exit_count").fill_null(0.0)
            )
            # Round the group trajectory_time to 2 decimal places
            group = group.with_columns(
                pl.col("trajectory_time").cast(pl.Float64).round(2)
            )

            group = group.sort(["trajectory_time"])
            times = group["trajectory_time"].to_numpy()
            cumulative = np.concatenate(([0], np.cumsum(group["exit_count"].to_numpy())))
            end_indices = np.searchsorted(times, np.round(times + dt_seconds, 2), side="left")
            for idx, current_time in enumerate(times):
                target_time = round(float(current_time + dt_seconds), 2)
                if target_time > max_time:
                    continue
                next_exit = cumulative[end_indices[idx]] - cumulative[idx]
                if current_time not in ground_truth_occupancy[link_id]:
                    ground_truth_occupancy[link_id][current_time] = {}
                ground_truth_occupancy[link_id][current_time][cell_id] = next_exit
        with open(output_file_address, "w") as f:
            json.dump(ground_truth_occupancy, f, indent=4)
        return output_file_address
        
    def get_next_link_exit_file(self, location, date, time):
        """
        Get the next link exit for the specified location, date, and time.
        """
        output_file_address = (
            self.params.cache_dir + "/" +
            self._get_filename(location, date, time) +
            f"_next_link_exit_{self.TASK_SCHEMA_VERSION}_" +
            self.params.get_hash_str(["dt"]) + "_" +
            self.geo_loader.get_hash_str() + ".json"
        )
        if os.path.isfile(output_file_address):
            return output_file_address
        
        cell_link_address = self.get_next_cell_exit_file(location, date, time)
        with open(cell_link_address, "r") as f:
            cell_exit_dict = json.load(f)
         
        # Departures from the link during [t, t+dt), counted when a vehicle's
        # link changes (the last cell's exits miss vehicles that skip it).
        rates = {int(link_id): {float(time): {} for time in times} for link_id, times in cell_exit_dict.items()}
        self._set_boundary_rates(rates, location, date, time, arrivals=False)
        dt_seconds = self.params.dt.to(Units.S).value
        link_exit_dict = {}
        for link_id, times in rates.items():
            last_cell = max(self.geo_loader.links[link_id].cells)
            link_exit_dict[link_id] = {timestamp: round(values[last_cell] * dt_seconds, 9)
                                       for timestamp, values in times.items()}

        with open(output_file_address, "w") as f:
            json.dump(link_exit_dict, f, indent=4)
        return output_file_address

    def activate_cumulative_dict_queue(self, location, date, time):
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        self.cumulative_counts_dict = self.get_cumulative_count_point_queue_spatial_queue(location, date, time)
        

    def activate_first_cell_inflow_dict(self, location, date, time):
        """
        Returns the first cell inflow dictionary for the specified location, date, and time.
        """
        self.first_cell_inflow_dict = self.get_first_cell_inflow_dict(location, date, time)

    def activate_first_cell_outflow_dict(self, location, date, time):
        """
        Returns the first cell outflow dictionary for the specified location, date, and time.
        """
        self.first_cell_outflow_dict = self.get_cell_outflow_dict(location, date, time)

    def activate_next_timestamp_occupancy(self, location, date, time):
        """
        Returns the next timestamp occupancy for the specified location, date, and time.
        """
        self.next_timestamp_occupancy_dict = self.get_next_timestamp_occupancy(location, date, time)
    
    def activate_cummulative_counts_ltm(self, location, date, time):
        """
        Returns the cumulative counts for the specified location, date, and time.
        """
        self.cumulative_counts_dict = self.get_cumulative_count_ltm(location, date, time)

    def activate_exit_cell(self, location, date, time):
        """
        Sets the exit cell values
        """
        exit_cell_file = self.exit_cells_files_dict.get((location, date, time), None)
        if exit_cell_file is None or not os.path.isfile(exit_cell_file):
            raise Exception(f"Exit file for {location}, {date}, {time} ")
        with open(exit_cell_file, "r") as f:
            self.exit_cells_values = json.load(f)
    
    def activate_exit_link(self, location, date, time):
        """
        Sets the exit link values
        """
        exit_link_file = self.exit_links_files_dict.get((location, date, time), None)
        if exit_link_file is None or not os.path.isfile(exit_link_file):
            raise Exception(f"Exit file for {location}, {date}, {time} ")
        with open(exit_link_file, "r") as f:
            self.exit_links_values = json.load(f)
        
    
    def activate_next_exit_cell(self, location, date, time):
        """
        Sets the next exit cell values
        """
        next_exit_cell_file = self.get_next_cell_exit_file(location, date, time)
        if next_exit_cell_file is None or not os.path.isfile(next_exit_cell_file):
            raise Exception(f"Next exit cell file for {location}, {date}, {time} not found")
        with open(next_exit_cell_file, "r") as f:
            self.next_exit_cell_values = convert_keys_to_float(json.load(f))
    
    def activate_next_exit_link(self, location, date, time):
        """
        Sets the next exit link values
        """
        next_exit_link_file = self.get_next_link_exit_file(location, date, time)
        if next_exit_link_file is None or not os.path.isfile(next_exit_link_file):
            raise Exception(f"Next exit link file for {location}, {date}, {time} not found")
        with open(next_exit_link_file, "r") as f:
            self.next_exit_link_values = convert_keys_to_float(json.load(f))

    def set_params(self, params: Parameters):
        """
        Set the parameters for the traffic model.
        
        Args:
            params (Parameters): Parameters object containing traffic model parameters.
        """
        self.params = params
    
    def get_next_timestamp_occupancy(self, location, date, time):
        """
        Returns the occupancy of the next timestamp for the specified location, date, and time.
        """
        # nbbi: Needs test

        file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time) +
            f"_next_timestamp_occupancy_{self.TASK_SCHEMA_VERSION}_" + self.geo_loader.get_hash_str()  + "_" +
           self.params.get_hash_str(['dt', 'free_flow_speed']) + ".json"
        )
        print(f"get_next_timestamp_occupancy File address: {file_address}")
        if os.path.isfile(file_address):
            with open(file_address, "r", encoding="utf-8") as f:
                next_timestamp_occupancy_dict = json.load(f)
            return convert_keys_to_float(next_timestamp_occupancy_dict)
        
        occupancy_df = self.density_exit_entry_files_dict.get(
            (location, date, time), None
        )
        if occupancy_df is None:
            raise ValueError(
                f"Occupancy file not found for {location}, {date}, {time}, "
                "for processing occupancy"
            )

        occupancy_df = pl.read_csv(occupancy_df)
        # For each timestamp (not timestep), get the occupancy of the next timestep(not timestamp)
        # Timestep is self.params.dt
        # Find the closest timestamp to the next timestep in the same link.
        occupancy_df = occupancy_df.sort(["link_id", "trajectory_time"])
        min_time = occupancy_df["trajectory_time"].min()
        max_time = occupancy_df["trajectory_time"].max()
        groups = occupancy_df.group_by(["link_id", "cell_id"])
        ground_truth_occupancy = []
        dt_seconds = self.params.dt.to(Units.S).value
        num_groups = occupancy_df.select(["link_id", "cell_id"]).unique().height
        for name, group in tqdm(groups, desc="Finding next timestamp occupancy", total=num_groups):
            link_id, cell_id = name[0], name[1]
            group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            group = group.with_columns(
                pl.col("on_cell").fill_null(0.0)
            )
            # Round the group trajectory_time to 2 decimal places
            group = group.with_columns(
                pl.col("trajectory_time").cast(pl.Float64).round(2)
            )

            group = group.sort(["trajectory_time"])
            times = group["trajectory_time"].to_numpy()
            occupancies = group["on_cell"].to_numpy()
            occupancies_by_time = dict(zip(times, occupancies))
            for idx, current_time in enumerate(times):
                target_time = round(float(current_time + dt_seconds), 2)
                if target_time > max_time:
                    continue
                next_occupancy = occupancies_by_time.get(target_time, 0)

                ground_truth_occupancy.append({
                    "link_id": link_id,
                    "trajectory_time": current_time,
                    "on_cell_now": occupancies[idx],
                    "on_cell_next": next_occupancy,
                    "target_time": target_time,
                    "cell_id": cell_id
                })

        ground_truth_occupancy_df = pl.DataFrame(ground_truth_occupancy)
        result = (
            ground_truth_occupancy_df.sort(["link_id", "trajectory_time", "cell_id"])
            .group_by(["link_id", "trajectory_time"])
            .agg([
                pl.col("on_cell_now").alias(f"on_cell_vector"),
                pl.col("on_cell_next").alias(f"on_cell_next_vector")
            ])
        )
        occcupancy_ground_truths = {}
        for row in result.iter_rows(named=True):
            if row["link_id"] not in occcupancy_ground_truths:
                occcupancy_ground_truths[row["link_id"]] = {}
            occcupancy_ground_truths[row["link_id"]][
                round(row["trajectory_time"], 2)
            ] = {"current_occupancy": row["on_cell_vector"], "next_occupancy": row["on_cell_next_vector"]}
        # Save the data to a JSON file
        with open(file_address, "w", encoding="utf-8") as f:
            json.dump(occcupancy_ground_truths, f, indent=4)
        return occcupancy_ground_truths
    def get_cummulative_counts(self,
                               link_df: pl.DataFrame,
                               target_time: Units.Quantity,
                               ):
        """
        For Point Queue and Spatial Queue.
        """
        # nbbi: Needs test
        if not isinstance(target_time, Units.Quantity):
            raise ValueError(f"target_time should be a Units.Quantity object. Got {type(target_time)}")
        target_time_value = target_time.to(Units.S).value
        link_df_unique_links = link_df.select("link_id").unique()
        if len(link_df_unique_links) != 1:
            raise ValueError(f"Link ID should be unique. Got {link_df_unique_links}")
        
        ordered = link_df.sort("trajectory_time")
        all_trajectory_times = ordered["trajectory_time"].to_numpy()
        closest_index = np.searchsorted(all_trajectory_times, target_time_value)
        if target_time_value < all_trajectory_times[0]:
            return 0.0, 0.0
        closest_index = min(closest_index, len(all_trajectory_times) - 1)
        cummulative_count_upstream = ordered["cumulative_link_entry"][closest_index]
        cummulative_count_downstream = ordered["cumulative_link_exit"][closest_index]
        
        return cummulative_count_upstream, cummulative_count_downstream

        
    def get_cummulative_counts_based_on_t(self, cumulative_counts_df: pl.DataFrame, t: Optional[Units.Quantity] = None, link_based_t: Optional[dict] = None) -> pl.DataFrame:
        """
        For Point Queue and Spatial Queue.
        """
        if t is not None:
            if not isinstance(t, Units.Quantity):
                raise ValueError(f"t should be a Units.Quantity object. Got {type(t)}")

        groups = cumulative_counts_df.group_by("link_id")
        num_groups = cumulative_counts_df.select(["link_id"]).unique().height

        final_cummulative_counts = {
            "link_id": [],
            "target_time": [],
            "cummulative_count_upstream_offset": [],
            "cummulative_count_downstream_offset": [],
            "trajectory_time": [],
            "cummulative_count_downstream": [],
            "cummulative_count_upstream": [],
            "entry_count": [],
            "current_number_of_vehicles": []
            
        }
        for link_id, group in tqdm(groups, total=num_groups, desc="Finding cumulative counts"):
            group = group.with_columns(group["trajectory_time"].cast(pl.Float64).round(2))
            link_id = link_id[0] if isinstance(link_id, (list, tuple)) else link_id
            group = group.sort(["trajectory_time"])
            all_trajectory_times = group["trajectory_time"].to_numpy()
            if link_based_t is not None:
                if link_id not in link_based_t or not isinstance(link_based_t[link_id], Units.Quantity):
                    raise ValueError(f"Missing time offset for link {link_id}")
                offset = link_based_t[link_id].to(Units.S).value
            elif t is not None:
                offset = t.to(Units.S).value
            else:
                raise ValueError("At least one of t or link_based_t should be provided.")
            target_times = np.round(all_trajectory_times + offset, 2)
            indices = np.searchsorted(all_trajectory_times, target_times)
            valid = target_times >= all_trajectory_times[0]
            indices = np.minimum(indices, len(all_trajectory_times) - 1)
            upstream = group["cumulative_link_entry"].to_numpy()
            downstream = group["cumulative_link_exit"].to_numpy()
            final_cummulative_counts["link_id"].extend([link_id] * len(group))
            final_cummulative_counts["target_time"].extend(target_times.tolist())
            final_cummulative_counts["cummulative_count_upstream_offset"].extend(
                np.where(valid, upstream[indices], 0.0).tolist())
            final_cummulative_counts["cummulative_count_downstream_offset"].extend(
                np.where(valid, downstream[indices], 0.0).tolist())
            final_cummulative_counts["trajectory_time"].extend(all_trajectory_times.tolist())
            final_cummulative_counts["cummulative_count_downstream"].extend(downstream.tolist())
            final_cummulative_counts["cummulative_count_upstream"].extend(upstream.tolist())
            final_cummulative_counts["entry_count"].extend(group["link_entry"].to_list())
            final_cummulative_counts["current_number_of_vehicles"].extend(
                group["current_number_of_vehicles"].to_list())

        return pl.DataFrame(final_cummulative_counts)


    def destruct(self):
        """
        Clears the dictionaries and the df.
        """
        self.cell_vector_occupancy_or_density_dict.clear()
        self.first_cell_inflow_dict.clear()
        self.traffic_light_status_dict.clear()
        self.cell_entries_dict.clear()
        self.cell_exits_dict.clear()
        self.df = pl.DataFrame({})


    def prepare_ctm_tasks(self, location, date, time):

        """
        Prepares the dictionaries and the df for further processing.
        """
        self.activate_tl_status_dict(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_first_cell_inflow_dict(location, date, time)
        self.activate_next_exit_cell(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)
        
        self.current_file_running = {
            "location": location,
            "date": date,
            "time": time
        }
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_ctm_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_ctm_substeps_v1_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'dt', 'alpha', 'jam_density_link', 'q_max', 'free_flow_speed'])}.json"
        )
        # for link_id, link in self.geo_loader.links.items():
        #     if not link.cells:
        #         raise ValueError(f"Link {link_id} has no cells. Please check the link data.")
        #     print(link)
        #     print(f"Link ID: {link_id}")
        #     for cell_id, cell in link.cells.items():
        #         print(cell)
        #         print()
        print(f"CTM File address: {file_address}")
        if os.path.isfile(file_address):
            self.tasks = json.load(open(file_address, "r", encoding="utf-8"))
            for index in range(len(self.tasks)):
                self.tasks[index]["dt"] = self.tasks[index]["dt"] * Units.S
                self.tasks[index]["inflow"] = {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.tasks[index]["inflow"].items()}
                self.tasks[index]["actual_outflow"] = {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.tasks[index]["actual_outflow"].items()}
                self.tasks[index]["q_max"] = self.tasks[index]["q_max"] * Units.PER_HR
                self.tasks[index]["free_flow_speed"] = self.tasks[index]["free_flow_speed"] * Units.KM_PER_HR
                self.tasks[index]["wave_speed"] = self.tasks[index]["wave_speed"] * Units.KM_PER_HR
              
            return
        self.tasks = [] # ["cell_occupancies list", "first_cell_inflow", "link_id", "is_tl", "tl_status"]
        cell_capacities = self.geo_loader.get_cell_capacities(self.params)
        
        # print cell length

        for link_id, cell_dict in self.next_timestamp_occupancy_dict.items():
            for trajectory_time, occupancy_list in cell_dict.items():
                self.tasks.append(
                    {
                        "occupancy_list": occupancy_list["current_occupancy"],
                        "cell_capacities": deepcopy(cell_capacities[link_id]),
                        "cell_lengths": [cell.get_length().to(Units.M).value for _, cell in sorted(self.geo_loader.links[link_id].cells.items())],
                        "next_occupancy": occupancy_list["next_occupancy"],
                        "q_max": self.params.q_max,
                        "free_flow_speed": self.params.free_flow_speed,
                        "wave_speed": self.params.wave_speed,
                        "inflow": {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.first_cell_inflow_dict[link_id].get(trajectory_time, 0).items()}, # nbbi: This part might be causing errors!
                        "actual_outflow": {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.first_cell_outflow_dict[link_id].get(trajectory_time, 0).items()},
                        "link_id": link_id,
                        "dt": self.params.dt,
                        "is_tl": self.is_tl(link_id),
                        "tl_status": self.tl_status(trajectory_time, link_id),
                        "trajectory_time": trajectory_time,
                        "flow_capacity": self.params.flow_capacity.to(1).value, # type: ignore
                        "alpha": self.params.alpha.to(1).value,
                        "next_exit": list((dict(sorted(self.next_exit_cell_values[link_id][trajectory_time].items(), key= lambda x: x[0]))).values())
                    }
                )
        with open(file_address, "w", encoding="utf-8") as f:
            copy_tasks = deepcopy(self.tasks)
            for index in range(len(self.tasks)):
                copy_tasks[index]["inflow"] = {cell_id: inflow.to(Units.PER_SEC).value for cell_id, inflow in copy_tasks[index]["inflow"].items()}
                copy_tasks[index]["actual_outflow"] = {cell_id: outflow.to(Units.PER_SEC).value for cell_id, outflow in copy_tasks[index]["actual_outflow"].items()}
                copy_tasks[index]["dt"] = copy_tasks[index]["dt"].to(Units.S).value
                copy_tasks[index]["q_max"] = copy_tasks[index]["q_max"].to(Units.PER_HR).value
                copy_tasks[index]["free_flow_speed"] = copy_tasks[index]["free_flow_speed"].to(Units.KM_PER_HR).value
                copy_tasks[index]["wave_speed"] = copy_tasks[index]["wave_speed"].to(Units.KM_PER_HR).value
            json.dump(copy_tasks, f, indent=4)
        self.destruct()
    

    def prepare_pq_tasks(self, location, date, time):
        """
        
        Prepares the necessary tasks for the specified location, date, and time.
        """
        self.activate_cumulative_dict_queue(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        self.activate_next_exit_link(location, date, time)
        self.activate_first_cell_inflow_dict(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)
        self.current_file_running = {
            "location": location,
            "date": date,
            "time": time
        }
        logger.debug(
            f"Preparing tasks for {location}, {date}, {time} with params: {self.params}"
        )
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_pq_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_{self.BOUNDARY_CACHE_VERSION}_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'free_flow_speed', 'dt', 'q_max'])}.json"
        )
        if os.path.isfile(file_address):
            self.tasks = json.load(open(file_address, "r", encoding="utf-8"))
            for index in range(len(self.tasks)):
                self.tasks[index]["dt"] = self.tasks[index]["dt"] * Units.S
                self.tasks[index]["q_max_up"] = self.tasks[index]["q_max_up"] * Units.PER_HR
                self.tasks[index]["q_max_down"] = self.tasks[index]["q_max_down"] * Units.PER_HR
                self.tasks[index]["inflow"] = {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.tasks[index]["inflow"].items()}
                self.tasks[index]["actual_outflow"] = {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.tasks[index]["actual_outflow"].items()}
            return
        tasks = []
        for link_id, cell_dict in self.cumulative_counts_dict.items(): # type: ignore
            for trajectory_time, data in cell_dict.items():
                if trajectory_time not in self.next_timestamp_occupancy_dict.get(link_id, {}):
                    continue
                tasks.append(
                    {
                        "q_max_up": self.params.q_max,
                        "q_max_down": self.params.q_max,
                        "next_occupancy": sum(self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]),
                        "cummulative_count_upstream_offset": data["cummulative_count_upstream_offset"],
                        "cummulative_count_downstream_offset": data["cummulative_count_downstream"],
                        "cummulative_count_upstream": data["cummulative_count_upstream"],
                        "cummulative_count_downstream": data["cummulative_count_downstream"],
                        "current_number_of_vehicles": data["current_number_of_vehicles"],
                        "actual_outflow": {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.first_cell_outflow_dict[link_id].get(trajectory_time, 0).items()},
                        "inflow": {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.first_cell_inflow_dict[link_id].get(trajectory_time, 0).items()},
                        "entry_count": data["entry_count"],
                        "dt": self.params.dt,
                        "trajectory_time": trajectory_time,
                        "tl_status": self.tl_status(trajectory_time, link_id),
                        "link_id": link_id,
                        "next_exit": self.next_exit_link_values[link_id][trajectory_time]
                    }
                )

        with open(file_address, "w", encoding="utf-8") as f:
            copy_tasks = deepcopy(tasks)
            for index in range(len(copy_tasks)):
                copy_tasks[index]["dt"] = copy_tasks[index]["dt"].to(Units.S).value
                copy_tasks[index]["q_max_up"] = copy_tasks[index]["q_max_up"].to(Units.PER_HR).value
                copy_tasks[index]["q_max_down"] = copy_tasks[index]["q_max_down"].to(Units.PER_HR).value
                copy_tasks[index]["inflow"] = {cell_id: inflow.to(Units.PER_SEC).value for cell_id, inflow in copy_tasks[index]["inflow"].items()}
                copy_tasks[index]["actual_outflow"] = {cell_id: outflow.to(Units.PER_SEC).value for cell_id, outflow in copy_tasks[index]["actual_outflow"].items()}
            json.dump(copy_tasks, f, indent=4)
        self.tasks = tasks
        self.destruct()
    
    def prepare_sq_tasks(self, location, date, time):
        """
        
        Prepares the necessary tasks for the specified location, date, and time.
        """
        self.activate_cumulative_dict_queue(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_next_exit_link(location, date, time)
        self.activate_first_cell_inflow_dict(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)
        self.current_file_running = {
            "location": location,
            "date": date,
            "time": time
        }
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_sq_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_{self.BOUNDARY_CACHE_VERSION}_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'free_flow_speed', 'dt', 'q_max', 'jam_density_link'])}.json"
        )
        if os.path.isfile(file_address):
            self.tasks = json.load(open(file_address, "r", encoding="utf-8"))
            for index in range(len(self.tasks)):
                self.tasks[index]["dt"] = self.tasks[index]["dt"] * Units.S
                self.tasks[index]["q_max_up"] = self.tasks[index]["q_max_up"] * Units.PER_HR
                self.tasks[index]["q_max_down"] = self.tasks[index]["q_max_down"] * Units.PER_HR
                self.tasks[index]["k_j"] = self.tasks[index]["k_j"] * Units.PER_KM
                self.tasks[index]["link_length"] = self.tasks[index]["link_length"] * Units.M
                self.tasks[index]["inflow"] = {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.tasks[index]["inflow"].items()}
                self.tasks[index]["actual_outflow"] = {cell_id: exit * Units.PER_SEC for cell_id, exit in self.tasks[index]["actual_outflow"].items()}
            return
        tasks = []
        for link_id, cell_dict in self.cumulative_counts_dict.items(): # type: ignore
            for trajectory_time, data in cell_dict.items():
                if trajectory_time not in self.next_timestamp_occupancy_dict.get(link_id, {}):
                    continue
                tasks.append(
                    {
                        "q_max_up": self.params.q_max,
                        "q_max_down": self.params.q_max,
                        "next_occupancy": sum(self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]),
                        "cummulative_count_upstream_offset": data["cummulative_count_upstream_offset"],
                        "cummulative_count_upstream": data["cummulative_count_upstream"],
                        "cummulative_count_downstream": data["cummulative_count_downstream"],
                        "current_number_of_vehicles": data["current_number_of_vehicles"],
                        "inflow": {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.first_cell_inflow_dict[link_id].get(trajectory_time, 0).items()},
                        "actual_outflow": {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.first_cell_outflow_dict[link_id].get(trajectory_time, 0).items()},
                        "dt": self.params.dt,
                        "trajectory_time": trajectory_time,
                        "tl_status": self.tl_status(trajectory_time, link_id),
                        "link_id": link_id,
                        "k_j": self.params.jam_density_link,
                        "entry_count": data["entry_count"],
                        "link_length": self.geo_loader.links[link_id].get_length(),
                        "next_exit": self.next_exit_link_values[link_id][trajectory_time]
                    }
                )
        self.tasks = tasks
        with open(file_address, "w", encoding="utf-8") as f:
            copy_tasks = deepcopy(tasks)
            for index in range(len(copy_tasks)):
                copy_tasks[index]["dt"] = copy_tasks[index]["dt"].to(Units.S).value
                copy_tasks[index]["q_max_up"] = copy_tasks[index]["q_max_up"].to(Units.PER_HR).value
                copy_tasks[index]["q_max_down"] = copy_tasks[index]["q_max_down"].to(Units.PER_HR).value
                copy_tasks[index]["k_j"] = copy_tasks[index]["k_j"].to(Units.PER_KM).value
                copy_tasks[index]["link_length"] = copy_tasks[index]["link_length"].to(Units.M).value
                copy_tasks[index]["inflow"] = {cell_id: inflow.to(Units.PER_SEC).value for cell_id, inflow in copy_tasks[index]["inflow"].items()}
                copy_tasks[index]["actual_outflow"] = {cell_id: exit.to(Units.PER_SEC).value for cell_id, exit in copy_tasks[index]["actual_outflow"].items()}
            json.dump(copy_tasks, f, indent=4)
        self.destruct()



    def prepare_ltm_link_tasks(self, location, date, time):
        """Build one link task per observed time for a common-boundary LTM."""
        self.activate_cumulative_dict_queue(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        self.activate_first_cell_inflow_dict(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)
        self.current_file_running = {"location": location, "date": date, "time": time}
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_ltm_link_tasks_"
            f"{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_{self.BOUNDARY_CACHE_VERSION}_"
            f"{self.geo_loader.get_hash_str()}_"
            f"{self.params.get_hash_str(['dt', 'free_flow_speed', 'wave_speed', 'jam_density_link', 'q_max'])}.json"
        )
        if os.path.isfile(file_address):
            with open(file_address, encoding="utf-8") as source:
                self.tasks = json.load(source)
            for task in self.tasks:
                task["dt"] *= Units.S
                task["link_length"] *= Units.M
                task["jam_density_link"] *= Units.PER_KM
                task["q_max"] *= Units.PER_HR
                task["inflow"] = {cell: value * Units.PER_SEC for cell, value in task["inflow"].items()}
                task["actual_outflow"] = {cell: value * Units.PER_SEC
                                          for cell, value in task["actual_outflow"].items()}
            return

        counts_file = self.link_cumulative_counts_file[(location, date, time)]
        counts_df = pl.read_csv(counts_file)
        wave_offsets = self.get_cummulative_counts_based_on_t(
            counts_df,
            link_based_t={link_id: self.params.dt - link.get_length() / self.params.wave_speed
                          for link_id, link in self.geo_loader.links.items()},
        )
        downstream_wave = {(row["link_id"], round(row["trajectory_time"], 2)):
                           row["cummulative_count_downstream_offset"]
                           for row in wave_offsets.iter_rows(named=True)}
        tasks = []
        for link_id, times in self.cumulative_counts_dict.items():
            for trajectory_time, data in times.items():
                if trajectory_time not in self.next_timestamp_occupancy_dict.get(link_id, {}):
                    continue
                tasks.append({
                    "task_type": "link",
                    "link_id": link_id,
                    "trajectory_time": trajectory_time,
                    "dt": self.params.dt,
                    "link_length": self.geo_loader.links[link_id].get_length(),
                    "jam_density_link": self.params.jam_density_link,
                    "q_max": self.params.q_max,
                    "N_up_free": data["cummulative_count_upstream_offset"],
                    "N_down_wave": downstream_wave[(link_id, trajectory_time)],
                    "N_up_current": data["cummulative_count_upstream"],
                    "N_down_current": data["cummulative_count_downstream"],
                    "current_number_of_vehicles": data["current_number_of_vehicles"],
                    "next_occupancy": sum(self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]),
                    "inflow": {cell_id: value * Units.PER_SEC for cell_id, value in
                               self.first_cell_inflow_dict[link_id][trajectory_time].items()},
                    "actual_outflow": {cell_id: value * Units.PER_SEC for cell_id, value in
                                       self.first_cell_outflow_dict[link_id][trajectory_time].items()},
                    "is_tl": self.is_tl(link_id),
                    "tl_status": self.tl_status(trajectory_time, link_id),
                })
        with open(file_address, "w", encoding="utf-8") as output:
            serialized = deepcopy(tasks)
            for task in serialized:
                task["dt"] = task["dt"].to(Units.S).value
                task["link_length"] = task["link_length"].to(Units.M).value
                task["jam_density_link"] = task["jam_density_link"].to(Units.PER_KM).value
                task["q_max"] = task["q_max"].to(Units.PER_HR).value
                task["inflow"] = {cell: value.to(Units.PER_SEC).value
                                  for cell, value in task["inflow"].items()}
                task["actual_outflow"] = {cell: value.to(Units.PER_SEC).value
                                          for cell, value in task["actual_outflow"].items()}
            json.dump(serialized, output, indent=4)
        self.tasks = tasks
        self.destruct()

    def prepare_ltm_tasks(self, location, date, time):
        """
        Prepares the necessary tasks for the specified location, date, and time.
        """
        self.activate_cummulative_counts_ltm(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_next_exit_cell(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)
        self.current_file_running = {
            "location": location,
            "date": date,
            "time": time
        }
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_ltm_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'free_flow_speed', 'dt', 'wave_speed', 'jam_density_link'])}.json"
        )
        if os.path.isfile(file_address):
            self.tasks = json.load(open(file_address, "r", encoding="utf-8"))
            for index in range(len(self.tasks)):
                self.tasks[index]["dt"] = self.tasks[index]["dt"] * Units.S
                self.tasks[index]["link_length"] = self.tasks[index]["link_length"] * Units.M
                self.tasks[index]["cell_length"] = self.tasks[index]["cell_length"] * Units.M
                self.tasks[index]["x"] = self.tasks[index]["x"] * Units.M
                self.tasks[index]["eps_x"]= self.tasks[index]["eps_x"] * Units.M
                self.tasks[index]["eps_t"]= self.tasks[index]["eps_t"] * Units.S
                self.tasks[index]["jam_density_link"] = self.tasks[index]["jam_density_link"] * Units.PER_KM
                self.tasks[index]["actual_outflow"] = self.tasks[index]["actual_outflow"] * Units.PER_SEC
            return
        tasks = []
        for link_id, cell_dict in self.cumulative_counts_dict.items(): # type: ignore
            for trajectory_time, data in cell_dict.items():

                for cell_id, cell in self.geo_loader.links[link_id].cells.items():
                    if trajectory_time not in self.next_timestamp_occupancy_dict[link_id]:
                        continue
                    if cell_id - 1 >= len(self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]):
                        print("Continuing because cell_id - 1 is bigger than the length of next_occupancy")
                        continue
                    tasks.append(
                        {
                            "link_id": link_id,
                            "dt": self.params.dt,
                            "cell_id": cell_id,
                            "tl_status": self.tl_status(trajectory_time, link_id),
                            "cell_length": self.geo_loader.links[link_id][cell_id].get_length(),
                            "link_length": self.geo_loader.links[link_id].get_length(),
                            "trajectory_time": trajectory_time,
                            "N_t_x_over_uf_0": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_t_x_over_uf_0"],
                            "N_t_linklength_minus_x_over_wave_L": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_t_linklength_minus_x_over_wave_L"],
                            "N_teps_x_over_uf_0":self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_teps_x_over_uf_0"],
                            "N_tpes_linklength_minus_x_over_wave_L":self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_tpes_linklength_minus_x_over_wave_L"],
                            "actual_outflow": self.first_cell_outflow_dict[link_id][trajectory_time][cell_id] * Units.PER_SEC,
                            "N_t_xeps_over_uf_0":self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_t_xeps_over_uf_0"],
                            "N_t_linklength_minus_xeps_over_wave_L": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["N_t_linklength_minus_xeps_over_wave_L"],
                            "x": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["x"] * Units.M,
                            "eps_x": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["eps_x"] * Units.M,
                            "eps_t": self.cumulative_counts_dict[link_id][trajectory_time][cell_id]["eps_t"] * Units.S,
                            "next_occupancy": self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"][int(cell_id)-1],
                            "jam_density_link": self.params.jam_density_link,
                            "next_exit": self.next_exit_cell_values[link_id][trajectory_time][cell_id]
                        }
                    )
        self.tasks = tasks
        with open(file_address, "w", encoding="utf-8") as f:
            copy_tasks = deepcopy(tasks)
            for index in range(len(copy_tasks)):
                copy_tasks[index]["dt"] = copy_tasks[index]["dt"].to(Units.S).value
                copy_tasks[index]["link_length"] = copy_tasks[index]["link_length"].to(Units.M).value
                copy_tasks[index]["cell_length"] = copy_tasks[index]["cell_length"].to(Units.M).value
                copy_tasks[index]["x"] = copy_tasks[index]["x"].to(Units.M).value
                copy_tasks[index]["eps_x"] = copy_tasks[index]["eps_x"].to(Units.M).value
                copy_tasks[index]["eps_t"] = copy_tasks[index]["eps_t"].to(Units.S).value
                copy_tasks[index]["jam_density_link"] = copy_tasks[index]["jam_density_link"].to(Units.PER_KM).value
                copy_tasks[index]["actual_outflow"] = copy_tasks[index]["actual_outflow"].to(Units.PER_SEC).value
            json.dump(copy_tasks, f, indent=4)
        self.destruct()
        self.tasks = tasks
    
    def get_headways_per_cell(self, location, date, time):
        """
        Compute space and time headways per cell and cache to JSON.

        Returns
        -------
        str
            Path to the JSON results file.

        Results schema
        --------------
        results = {
            "space_headway": {
                link_id: {
                    trajectory_time: {
                        cell_id: [0.0, dx12, dx23, ...]      # meters, sorted front-to-back
                    }, ...
                }, ...
            },
            "time_headway": {
                link_id: {
                    trajectory_time: {
                        cell_id: [dt_to_next, dt_to_next, ...]  # seconds; one or more if multiple arrivals share the same time
                    }, ...
                }, ...
            }
        }
        """
        import os, json
        import numpy as np
        import polars as pl
        from shapely.geometry import Point as _SPoint, LineString as _SLineString
        from shapely.ops import transform as _sxfm
        from pyproj import Transformer

        # ---------- 0) cache path ----------
        output_file_address = (
            self.params.cache_dir + "/" + self._get_filename(location, date, time)
            + "_headsway_" + self.params.get_hash_str(["dt"]) + "_"
            + self.geo_loader.get_hash_str() + ".json"
        )
        if os.path.isfile(output_file_address):
            return output_file_address

        # ---------- 1) load CSV ----------
        fully_process_file = self.files_dict[(location, date, time)]
        df = pl.read_csv(fully_process_file)

        # Expect columns: link_id, cell_id, lat, lon, track_id, trajectory_time
        # Basic sanity
        required_cols = {"link_id", "cell_id", "lat", "lon", "track_id", "trajectory_time"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        # ---------- 2) choose a metric CRS (UTM) based on median lon/lat ----------
        lon_med = float(df.select(pl.col("lon").median()).item())
        lat_med = float(df.select(pl.col("lat").median()).item())
        zone = int((lon_med + 180) // 6) + 1
        epsg = 32600 + zone if lat_med >= 0 else 32700 + zone  # 326xx=N, 327xx=S
        to_m = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform

        # ---------- 3) precompute cell LineStrings and lengths in METERS ----------
        # We assume self.geo_loader.links[link_id].cells[cell_id] has attributes: _from, _to  (as Shapely Points in lon/lat)
        line_by_cell = {}
        length_by_cell_m = {}
        unique_cells = set(tuple(x) for x in df.select(["link_id", "cell_id"]).to_numpy())
        for link_id, cell_id in unique_cells:
            link = self.geo_loader.links[int(link_id)]
            cell = link.cells[int(cell_id)]
            p1_m = _sxfm(to_m, cell._from)  # shapely Point in meters
            p2_m = _sxfm(to_m, cell._to)
            line = _SLineString([p1_m, p2_m])
            line_by_cell[(int(link_id), int(cell_id))] = line
            length_by_cell_m[(int(link_id), int(cell_id))] = float(line.length)

        # ---------- 4) compute distance-from-start along the cell (meters) ----------
        # Use linear referencing (project) onto the cell lines.
        # (You could vectorize, but this is clearer and robust.)
        link_ids = df["link_id"].to_numpy()
        cell_ids = df["cell_id"].to_numpy()
        lats = df["lat"].to_numpy()
        lons = df["lon"].to_numpy()

        dist_from_start_m = np.empty(len(df), dtype=float)
        for i in range(len(df)):
            key = (int(link_ids[i]), int(cell_ids[i]))
            line = line_by_cell[key]
            pt_m = _SPoint(*to_m(float(lons[i]), float(lats[i])))
            dist_from_start_m[i] = float(line.project(pt_m))  # meters along the line

        df = df.with_columns(pl.Series("distance_from_cell_start_m", dist_from_start_m))

        # ---------- 5) SPACE HEADWAY: per (t, link, cell) ----------
        space_headway = {}
        for (t, link, cell), group in df.group_by(["trajectory_time", "link_id", "cell_id"]):
            t_py = float(t) if not isinstance(t, float) else t
            link_py = int(link)
            cell_py = int(cell)

            group = group.sort("distance_from_cell_start_m")
            d = group["distance_from_cell_start_m"].to_numpy()
            if len(d) == 0:
                seq = []
            elif len(d) == 1:
                seq = [0.0]
            else:
                seq = [0.0] + np.diff(d).tolist()

            space_headway.setdefault(link_py, {}).setdefault(t_py, {})[cell_py] = seq

        # ---------- 6) TIME HEADWAY: per (link, cell) arrival series; store keyed by the earlier arrival time ----------
        time_headway = {}
        for link_id, cell_id in unique_cells:
            link_py = int(link_id)
            cell_py = int(cell_id)

            cell_len_m = length_by_cell_m[(link_py, cell_py)]
            detector_s = 0.5 * cell_len_m  # mid-cell virtual detector

            g = df.filter((pl.col("link_id") == link_py) & (pl.col("cell_id") == cell_py)) \
                .select(["track_id", "trajectory_time", "distance_from_cell_start_m"])

            # Collect first crossing time per track (if any)
            arrivals = []
            for track_id, inner in g.group_by("track_id"):
                inner = inner.sort("trajectory_time")
                s = inner["distance_from_cell_start_m"].to_numpy()
                t = inner["trajectory_time"].to_numpy()
                idxs = np.nonzero(s >= detector_s)[0]
                if len(idxs) > 0:
                    arrivals.append(float(t[idxs[0]]))

            if not arrivals:
                # keep schema consistent: no trajectory_time keys for this (link, cell)
                continue

            arrivals = np.array(sorted(arrivals), dtype=float)
            dts = np.diff(arrivals)  # seconds (assuming trajectory_time is in seconds)

            # Store by the earlier arrival time; allow multiple dt values per same time (list)
            for i in range(len(dts)):
                t0 = float(arrivals[i])
                dt = float(dts[i])
                time_headway.setdefault(link_py, {}).setdefault(t0, {}).setdefault(cell_py, []).append(dt)

        # ---------- 7) persist ----------
        results = {"time_headway": time_headway, "space_headway": space_headway}
        os.makedirs(os.path.dirname(output_file_address), exist_ok=True)
        with open(output_file_address, "w") as f:
            json.dump(results, f)
        return output_file_address


    @staticmethod
    def _fill_missing_speeds(group):
        """Carry observed cell speed forward without reading a later frame."""
        return group.with_columns(
            pl.col("speed").cast(pl.Float64).forward_fill().fill_null(0.0)
        )

    def get_average_speeds_per_cell(self, location, date, time):
        """
        Returns a dictionary with dict[link_id][trajectory_time] = list(average speed)
        """
        # nbbi: Needs test
        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_average_speeds_per_cell_causal_v1_" +
            f"{self.geo_loader.get_hash_str()}.json"
        )
        if os.path.isfile(file_address):
            with open(file_address, "r", encoding="utf-8") as f:
                average_speeds_per_cell = json.load(f)
            return convert_keys_to_float(average_speeds_per_cell)
        
        wlc_df = self.files_dict.get(
            (location, date, time), None
        )
        if wlc_df is None:
            raise ValueError(
                f"File not found for {location}, {date}, {time}, "
                "for processing average speeds"
            )
        wlc_df = pl.read_csv(wlc_df)
        wlc_df = wlc_df.with_columns(
            pl.col("trajectory_time").cast(pl.Float64).round(2)
        )
        groups = wlc_df.group_by(["link_id", "cell_id"])
        groups_length = wlc_df.select(["link_id", "cell_id"]).unique().height
        average_speeds = {}
        min_time = wlc_df["trajectory_time"].min()
        max_time = wlc_df["trajectory_time"].max()
        completed_df = pl.DataFrame({})
        for name, group in tqdm(groups, desc="Finding average speeds", total=groups_length):
            group = group.sort(["trajectory_time"])
            link_id, cell_id = name[0], name[1]
            filled_group = fill_missing_timestamps(
                group,
                "trajectory_time",
                self.time_interval,
                min_time, # type: ignore
                max_time # type: ignore
            )
            filled_group = self._fill_missing_speeds(filled_group).with_columns([
                pl.col("link_id").fill_null(link_id),
                pl.col("cell_id").fill_null(cell_id),
                pl.col("trajectory_time").cast(pl.Float64).round(2)
            ])
            completed_df = pl.concat([completed_df, filled_group])
        
        groups = completed_df.group_by(["link_id", "trajectory_time"])
        groups_length = completed_df.select(["link_id", "trajectory_time"]).unique().height
        all_average_speeds = {}
        for name, group in tqdm(groups, desc="Finding average speeds", total=groups_length):
            link_id, trajectory_time = name[0], name[1]
            summation_speed = {cell_id: 0 for cell_id in self.geo_loader.links[link_id].cells.keys()}
            count = {cell_id: 0 for cell_id in self.geo_loader.links[link_id].cells.keys()}
            average_speed = {cell_id: 0.0 for cell_id in self.geo_loader.links[link_id].cells.keys()}
            for row in group.iter_rows(named=True):
                cell_id = row["cell_id"]
                speed = row["speed"]
                summation_speed[cell_id] += speed
                count[cell_id] += 1
            
            for cell_id in self.geo_loader.links[link_id].cells.keys():
                if count[cell_id] != 0:
                    average_speed[cell_id] = summation_speed[cell_id] / count[cell_id]
                else:
                    average_speed[cell_id] = 0.0
            if link_id not in all_average_speeds:
                all_average_speeds[link_id] = {}
            all_average_speeds[link_id][trajectory_time] = list(dict(sorted(average_speed.items(), key= lambda x: x[0])).values())

        with open(file_address, "w", encoding="utf-8") as f:
            json.dump(all_average_speeds, f, indent=4)
        return all_average_speeds
        
        

    def prepare_pw_tasks(self, location, date, time):
        """
        Preparing pw tasks
        """
        self.activate_occupancy_density_entry_exit_dict(location, date, time, "density")
        average_speeds = self.get_average_speeds_per_cell(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_first_cell_inflow_dict(location, date, time)
        self.activate_first_cell_outflow_dict(location, date, time)


        file_address = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_pw_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_pw_boundary_v2_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'free_flow_speed', 'dt', 'jam_density_link'])}.json"
        )

        self.current_file_running = {
            "location": location,
            "date": date,
            "time": time
        }

        if not isinstance(self.cell_vector_occupancy_or_density_dict, dict):
            raise ValueError(f"self.cell_vector_occupancy_or_density_dict should be a dictionary. Got {type(self.cell_vector_occupancy_or_density_dict)}")

        if os.path.isfile(file_address):
            self.tasks = json.load(open(file_address, "r", encoding="utf-8"))
            for index in range(len(self.tasks)):
                self.tasks[index]["dt"] = self.tasks[index]["dt"] * Units.S
                self.tasks[index]["jam_density_link"] = self.tasks[index]["jam_density_link"] * Units.PER_KM
                self.tasks[index]["cell_lengths"] = [length * Units.M for length in self.tasks[index]["cell_lengths"]]
                self.tasks[index]["densities"] = [density * Units.PER_M for density in self.tasks[index]["densities"]]
                self.tasks[index]["speeds"] = [speed * Units.KM_PER_HR for speed in self.tasks[index]["speeds"]]
                self.tasks[index]["free_flow_speed"] = self.tasks[index]["free_flow_speed"] * Units.KM_PER_HR
                self.tasks[index]["inflow"] = {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.tasks[index]["inflow"].items()}
                self.tasks[index]["actual_outflow"] = {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.tasks[index]["actual_outflow"].items()}
            return
        
        self.tasks = []
        
        for link_id in tqdm(self.cell_vector_occupancy_or_density_dict.keys(), desc="Preparing pw tasks"):
            if not isinstance(self.cell_vector_occupancy_or_density_dict[link_id], dict):
                raise ValueError(f"self.cell_vector_occupancy_or_density_dict[{link_id}] should be a dictionary. Got {type(self.cell_vector_occupancy_or_density_dict[link_id])}")
            for trajectory_time in self.cell_vector_occupancy_or_density_dict[link_id].keys():
                if trajectory_time not in self.next_timestamp_occupancy_dict.get(link_id, {}):
                    continue
                
                density = self.cell_vector_occupancy_or_density_dict[link_id][trajectory_time]
                density_unit = [
                    density_value * Units.PER_M for density_value in density
                ]

                cell_length = [self.geo_loader.links[link_id].cells[i+1].get_length() for i in range(len(density))]
                speeds = average_speeds[link_id][trajectory_time]
                speeds_unit = [speed * Units.KM_PER_HR for speed in speeds]
                if len(density_unit) != len(cell_length):
                    raise ValueError(f"Density and cell length should be the same length. Got {len(density_unit)} and {len(cell_length)}")
                if len(density_unit) != len(speeds_unit):
                    raise ValueError(f"Density and speeds should be the same length. Got {len(density_unit)} and {len(speeds_unit)}")
                next_occupancy = self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]
                tl_status = self.tl_status(trajectory_time, link_id)
                self.tasks.append(
                    {
                        "link_id": link_id,
                        "trajectory_time": trajectory_time,
                        "densities": density_unit,
                        "cell_lengths": cell_length, # It's a list!
                        "speeds": speeds_unit,
                        "dt": self.params.dt,
                        "inflow": {cell_id: inflow * Units.PER_SEC for cell_id, inflow in self.first_cell_inflow_dict[link_id].get(trajectory_time, 0).items()},
                        "actual_outflow": {cell_id: outflow * Units.PER_SEC for cell_id, outflow in self.first_cell_outflow_dict[link_id].get(trajectory_time, 0).items()},
                        "jam_density_link": self.params.jam_density_link,
                        "tl_status": tl_status,
                        "free_flow_speed": self.params.free_flow_speed,
                        "next_occupancy": next_occupancy,
                    }
                )
        with open(file_address, "w", encoding="utf-8") as f:
            copy_tasks = deepcopy(self.tasks)
            for index in range(len(copy_tasks)):
                copy_tasks[index]["dt"] = copy_tasks[index]["dt"].to(Units.S).value
                copy_tasks[index]["jam_density_link"] = copy_tasks[index]["jam_density_link"].to(Units.PER_KM).value
                copy_tasks[index]["cell_lengths"] = [length.to(Units.M).value for length in copy_tasks[index]["cell_lengths"]]
                copy_tasks[index]["densities"] = [density.to(Units.PER_M).value for density in copy_tasks[index]["densities"]]
                copy_tasks[index]["speeds"] = [speed.to(Units.KM_PER_HR).value for speed in copy_tasks[index]["speeds"]]
                copy_tasks[index]["free_flow_speed"] = copy_tasks[index]["free_flow_speed"].to(Units.KM_PER_HR).value
                copy_tasks[index]["inflow"] = {cell_id: inflow.to(Units.PER_SEC).value for cell_id, inflow in copy_tasks[index]["inflow"].items()}
                copy_tasks[index]["actual_outflow"] = {cell_id: outflow.to(Units.PER_SEC).value for cell_id, outflow in copy_tasks[index]["actual_outflow"].items()}
            json.dump(copy_tasks, f, indent=4)
        self.destruct()

    
    def prepare_actuals(self, location: str, date: str, time: str):
        """
        Prepares the tasks for the specified class name.
        
        Args:
            class_name (str): The name of the class to prepare tasks for.
            fp_location (str): The location of the file.
            fp_date (str): The date of the file.
            fp_time (str): The time of the file.
        """
        self.activate_first_cell_outflow_dict(location, date, time)
        self.activate_next_timestamp_occupancy(location, date, time)
        self.activate_tl_status_dict(location, date, time)
        output_file = (
            self.params.cache_dir + "/" +
            f"{self._get_filename(location, date, time)}_prepared_actuals_tasks_{self.TASK_SCHEMA_VERSION}_{self.SIGNAL_CACHE_VERSION}_actual_fd_v1_"
            f"{self.geo_loader.get_hash_str()}_{self.params.get_hash_str(['cache_dir', 'dt'])}.json"
        )
        if os.path.isfile(output_file):
            self.tasks = json.load(open(output_file, "r", encoding="utf-8"))
            return
        
        tasks = []
        for link_id, cell_dict in self.first_cell_outflow_dict.items():
            for trajectory_time, data in cell_dict.items():
                if link_id not in self.next_timestamp_occupancy_dict:
                    continue
                if trajectory_time not in self.next_timestamp_occupancy_dict[link_id]:
                    continue
                next_occupancy = self.next_timestamp_occupancy_dict[link_id][trajectory_time]["next_occupancy"]
                last_cell_id = len(next_occupancy)
                last_cell_outflow = data[last_cell_id] if last_cell_id in data else 0
                for cell_id, outflow in data.items():
                    tasks.append(
                        {
                            "link_id": link_id,
                            "trajectory_time": trajectory_time,
                            "q_link": (last_cell_outflow * Units.PER_SEC).to(Units.PER_HR).value,
                            "k_link": (sum([next_occupancy_value for next_occupancy_value in next_occupancy]) / self.geo_loader.links[link_id].get_length()).to(Units.PER_KM).value,  # type: ignore
                            "cell_id": cell_id,
                            "tl_status": self.tl_status(trajectory_time, link_id),
                            "k_cell": (next_occupancy[int(cell_id)-1] / self.geo_loader.links[link_id].cells[cell_id].get_length()).to(Units.PER_KM).value,  # type: ignore
                            "q_cell": (outflow * Units.PER_SEC).to(Units.PER_HR).value,
                        }
                    )                    
        self.tasks = tasks
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.tasks, f, ensure_ascii=False, indent=4)
        return self.tasks

        
          

    def prepare(self, class_name: str, fp_location: str, fp_date: str, fp_time: str):
        """
        Prepares the data for the specified class name.
        
        Args:
            class_name (str): The name of the class to prepare data for.
            fp_location (str): The location of the file.
            fp_date (str): The date of the file.
            fp_time (str): The time of the file.
        """
        if class_name == "CTM":
            self.prepare_ctm_tasks(
                fp_location,
                fp_date,
                fp_time
            )
        elif class_name == "PointQueue":
            self.prepare_pq_tasks(
                fp_location,
                fp_date,
                fp_time
            )
        elif class_name == "SpatialQueue":
            self.prepare_sq_tasks(
                fp_location,
                fp_date,
                fp_time
            )
        elif class_name == "LTM":
            self.prepare_ltm_link_tasks(
                fp_location,
                fp_date,
                fp_time
            )
        elif class_name == "PW":
            self.prepare_pw_tasks(
                fp_location,
                fp_date,
                fp_time
            )
        elif class_name == "Actuals":
            self.prepare_actuals(
                fp_location,
                fp_date,
                fp_time
            )
        else:
            raise ValueError(f"Unknown class name: {class_name}")

    

if __name__ == "__main__":
    params = Parameters()
    intersection_locations = (
        pl.read_csv(".cache/traffic_lights.csv")
        .to_numpy()
        .tolist()   # It's format is [lat, lon]
    )
    intersection_locations = [
        POINT(loc[1], loc[0])
        for loc in intersection_locations
    ]  # It's format is [lat, lon]
    geo_loader = GeoLoader(
        locations=intersection_locations,
        cell_length=20
    )
    dl = DataLoader(
        fp_location="d1",
        fp_date="20181029",
        fp_time="0800_0830",
        geo_loader=geo_loader,
        params=params
    )
