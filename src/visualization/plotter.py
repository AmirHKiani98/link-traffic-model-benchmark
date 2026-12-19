 
"""
Plotter library for visualizing the data.
"""
import json
import math
import os
from typing import Optional
import polars as pl
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib
import pandas as pd
from tqdm import tqdm
import numpy as np
from shapely.geometry import Point as POINT
from src.preprocessing.geo_loader import GeoLoader
from src.common_utility.units import Units
from pyproj import Geod
import matplotlib.cm as cm
import seaborn as sns
import matplotlib.lines as mlines
color_map = plt.get_cmap('tab20')

GEOD = Geod(ellps="WGS84")
matplotlib.set_loglevel("warning")


def downstream_outflow(cell_outflows):
    """Return the observed rate at a link's last cell cross-section."""
    if isinstance(cell_outflows, dict):
        if not cell_outflows:
            raise ValueError("Missing observed cell outflows")
        last_cell_id = max(cell_outflows, key=lambda cell_id: float(cell_id))
        return float(cell_outflows[last_cell_id])
    if not cell_outflows:
        raise ValueError("Missing observed cell outflows")
    return float(cell_outflows[-1])


class Plotter:
    """
    A class for visualizing data using various plotting libraries.
    Attributes:
        data (Any): The data to be visualized.
    Methods:
        plot():
            Generates a plot of the data. This is a placeholder method and should be
            implemented using a plotting library such as matplotlib or seaborn.
    """
    def __init__(self, cache_dir: str):
        """
        Initializes the Plotter with the cache directory.

        Args:
            cache_dir (str): The directory where cached data is stored.
            traffic_model (str): The traffic model to be used for visualization.
        """
        self.cache_dir = cache_dir
        

        self.errors = {}
        self.errors_flow = {}
        all_errors_path = f"{self.cache_dir}/all_errors.json"
        all_errors_flow_path = f"{self.cache_dir}/all_errors_flow.json"

        if os.path.exists(all_errors_path):
            with open(all_errors_path, "r") as f:
                self.errors = json.load(f)
        if os.path.exists(all_errors_flow_path):
            with open(all_errors_flow_path, "r") as f:
                self.errors_flow = json.load(f)
        self.max_density = float("-inf")
        self.min_density = float("inf")
        self.max_flow = float("-inf")
        self.min_flow = float("inf")
        min_max_path = f"{self.cache_dir}/maxes_mins.json"
        if os.path.exists(min_max_path):
            with open(min_max_path, "r") as f:
                data = json.load(f)
                self.max_density = data.get("max_density")
                self.min_density = data.get("min_density")
                self.max_flow = data.get("max_flow")
                self.min_flow = data.get("min_flow")
        self.max_density = 2.0
        self.min_density = 0.0
        self.max_flow = 8000
        self.min_flow = 0.0
    
    def format_colorbar(self, ax, data, label_fontsize=20, tick_fontsize=15, ytick_modulo=50, tick_fontsize_x=18):
        """
        Format the colorbar and axis tick labels for a heatmap.

        Args:
            ax (matplotlib.Axes): The Axes object returned by seaborn heatmap.
            data (pd.DataFrame): The data used to generate the heatmap, to access index for y-axis ticks.
            label_fontsize (int): Font size for the colorbar label.
            tick_fontsize (int): Font size for the colorbar tick labels.
            ytick_modulo (int): Only show y-axis tick labels where the corresponding index value % ytick_modulo == 0.
            tick_fontsize_x (int): Font size for the x-axis tick labels.
        """
        # Ensure data index is available
        data_index = data.index

        # Format the colorbar label and tick size
        try:
            colorbar = ax.collections[0].colorbar
            colorbar.ax.set_ylabel(colorbar.ax.get_ylabel(), fontsize=label_fontsize)
            colorbar.ax.tick_params(labelsize=tick_fontsize)
        except (AttributeError, IndexError):
            print("Warning: Colorbar formatting skipped — no colorbar found.")
        
        # Format y-axis ticks based on data index
        tick_positions = []
        tick_labels = []

        for i, val in enumerate(data_index):
            try:
                numeric_val = float(val)
                if numeric_val % ytick_modulo == 0:
                    tick_positions.append(i)
                    tick_labels.append(str(int(numeric_val)) if numeric_val.is_integer() else str(numeric_val))
            except (ValueError, TypeError):
                continue

        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels, fontsize=tick_fontsize)

        # Format x-axis tick labels
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_fontsize_x)




    def _get_geo_loader(self, geo_loader_hash: str):

        return GeoLoader(
            locations=None,
            cache=self.cache_dir,
            hash_str=geo_loader_hash
        )

    def _get_link_lengths(self, geo_loader_hash: str) -> dict:
        """
        Get the link lengths from the geo loader.
        Args:
            geo_loader_hash (str): The hash of the geo loader.
        Returns:
            dict: A dictionary mapping link IDs to their lengths.
        """
        geo_loader = self._get_geo_loader(geo_loader_hash)
        return {
            link_id: link.get_length().to(Units.M).value
            for link_id, link in geo_loader.links.items()
        }
    def _get_cell_length(self, geo_loader_hash: str) -> dict:
        """
        Get the cell lengths from the geo loader.
        Args:
            geo_loader_hash (str): The hash of the geo loader.
        Returns:
            dict: A dictionary mapping link IDs to their cell lengths.
        """
        geo_loader = self._get_geo_loader(geo_loader_hash)
        return {
            link_id: {
                cell_id: cell.get_length().to(Units.M).value for cell_id, cell in link.cells.items()
            } for link_id, link in geo_loader.links.items()
        }

    

    def get_parameters(self, file_name: str):
        """
        Find parameters from the file name.

        Args:
            file_name (str): The name of the file to extract parameters from.
        Returns:
            dict: A dictionary containing the extracted parameters.
        """
        params_file_name = file_name.split("_")[-1]
        path_to_params_file = f"{self.cache_dir}/params/{params_file_name}"
        if os.path.exists(path_to_params_file):
            with open(path_to_params_file, "r") as f:
                params = json.load(f)
            return params
        else:
            raise FileNotFoundError(f"Parameters file not found: {path_to_params_file}")
        
    
    def plot_point_queue_spatial_queue(self,
            data_file_name: str,
            hash_params: str,
            hash_geo: str,
            traffic_model: str,
            params: Optional[tuple] = None
    ):
        """
        Plotting the actual and predicted values for PointQueue and SpatialQueue models.
        Args:
            data_file_name (str): The name of the file to plot.
            hash_params (str): The hash of the parameters.
            hash_geo (str): The hash of the geo.
            traffic_model (str): The name of the traffic model.
            params (tuple, optional): Parameters to save with the error. Defaults to None.
        """
        file_name = f"{self.cache_dir}/{traffic_model}/{data_file_name}_{hash_geo}_{hash_params}.json"
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File not found: {file_name}")
        # Read geo
        cells_df = pl.read_csv(
            f"{self.cache_dir}/cells_{hash_geo}.csv"
        )
        cells_dict = cells_df.group_by("link_id").agg(
            pl.col("cell_id").count().alias("num_cells"),
            pl.col("cell_length_meters").sum().alias("link_length")
        ).to_dict(as_series=False)
        cells_dict = {cells_dict["link_id"][i]: {"num_cells": cells_dict["num_cells"][i], "link_length": cells_dict["link_length"][i]} for i in range(len(cells_dict["link_id"]))}

        with open(file_name, 'r') as f:
            json_data = json.load(f)
            
            # Flatten the nested structures if needed
            flattened_data = []
            for record in json_data:
                flat_record = {}
                for key, value in record.items():
                    if key == "actual_outflow":
                        flat_record[key] = downstream_outflow(value)
                    elif isinstance(value, (list, dict)):
                        # Convert complex types to string for visualization
                        if isinstance(value, list):
                            flat_record[key] = value
                        elif isinstance(value, dict):
                            v = dict(sorted(value.items(), key=lambda x: x[0]))
                            flat_record[key] = list(v.values())
                        
                    else:
                        flat_record[key] = value
                flattened_data.append(flat_record)
            data = pl.DataFrame(flattened_data, strict=False)
        data = data.filter((pl.col("link_id") != 5))
        link_lengths = self._get_link_lengths(hash_geo)
        if not link_lengths:
            raise ValueError(f"No link lengths found for geo hash: {hash_geo}")
        data = data.with_columns(
            pl.col("link_id").cast(pl.Int64).replace(link_lengths).alias("link_length"),
            pl.col("link_id").cast(pl.Int64)
        )

        
        

        all_rmse_data = []
        average_error = 0
        average_flow = 0
        n = 0
        actual_min, actual_max = float("inf"), float("-inf")
        predicted_min, predicted_max = float("inf"), float("-inf")

        predicted_min, predicted_max = float("inf"), float("-inf")
        predicted_min_flow, predicted_max_flow = float("inf"), float("-inf")
        for row in tqdm(data.iter_rows(named=True), desc="Collecting error data for all links"):
            link_id = int(row["link_id"])
            trajectory_time = row["trajectory_time"]
            new_occupancy = max(0, row["new_occupancy"])
            next_occupancy = max(0, row["next_occupancy"])
            predicted_density = new_occupancy / row["link_length"]
            actual_density = next_occupancy / row["link_length"]
            squared_error = (actual_density - predicted_density) ** 2
            outflow = max(0, row["new_outflow"])
            # Queue models predict discharge at the downstream end of a link.
            sum_actual_outflow = max(0, row["actual_outflow"])
            sum_outflow = outflow
            flow_error = abs(sum_actual_outflow - sum_outflow)

            for i in range(cells_dict[link_id]["num_cells"]):
                
                all_rmse_data.append({
                    "link_id": link_id,
                    "trajectory_time": trajectory_time,
                    "squared_error": squared_error,
                    "actual_cell_density": actual_density,
                    "predicted_cell_density": predicted_density,
                    "cell_id": i + 1,
                    "link_cell_id": f"link {link_id} cell {i+1}",
                    "actual_flow": sum_actual_outflow,
                    "predicted_flow": sum_outflow,
                    "flow_error": flow_error
                })
                # print(squared_error)
            # Count each link/time observation once, even when the heatmap
            # repeats its link value across display cells.
            average_error += squared_error
            average_flow += flow_error
            n += 1

            actual_min = min(actual_min, actual_density)
            actual_max = max(actual_max, actual_density)
            predicted_min = min(predicted_min, predicted_density)
            predicted_max = max(predicted_max, predicted_density)
            predicted_min_flow = min(predicted_min_flow, sum_actual_outflow, sum_outflow)
            predicted_max_flow = max(predicted_max_flow, sum_actual_outflow, sum_outflow)
            predicted_max_flow = max(predicted_max_flow, sum_actual_outflow, sum_outflow)
        if not all_rmse_data:
                print("No error data to plot.")
                return
        # self.max_density = max(self.max_density, predicted_max)
        # self.min_density = min(self.min_density, predicted_min)
        # self.max_flow = max(self.max_flow, predicted_max_flow)
        # self.min_flow = min(self.min_flow, predicted_min_flow)
        df = pd.DataFrame(all_rmse_data)
        sorted_cols = sorted(df["link_cell_id"].unique(), key=lambda x: (int(x.split()[1]), int(x.split()[3])))

        figure_path = f"{self.cache_dir}/results/{self.get_base_name_without_extension(file_name)}/{traffic_model}/"
        os.makedirs(figure_path, exist_ok=True)

        # --- Error Heatmap ---
        error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="squared_error")
        error_data = error_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            error_data,
            cmap="Reds",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Density Error ${\frac{Veh}{m}}^2$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, error_data)
        plt.title(f"Error Heatmap for All Links ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "error_density.png")
        plt.close()

        # --- Actual Density Heatmap ---
        actual_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_cell_density")
        actual_data = actual_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_data,
            cmap="Blues",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Actual Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Density Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_density.png")
        plt.close()

        # --- Predicted Density Heatmap ---
        predicted_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_cell_density")
        predicted_data = predicted_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_data,
            cmap="Greens",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Predicted Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Density Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_density.png")
        plt.close()

        # --- Save error if params provided ---
        if params is not None:
            if traffic_model not in self.errors:
                self.errors[traffic_model] = {}
            if traffic_model not in self.errors_flow:
                self.errors_flow[traffic_model] = {}
            str_key = str(params)
            self.errors[traffic_model][str_key] = math.sqrt(average_error / n)
            self.errors_flow[traffic_model][str_key] = average_flow / n
            self.save_errors()

        # Flow
        flow_error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="flow_error")

        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            flow_error_data,
            vmin=self.min_flow,
            vmax=self.max_flow,
            cmap="Reds",
            cbar_kws={'label': r'Flow Error $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Flow Error Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "flow_error.png")
        plt.close()

        # Actual Flow
        actual_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_flow")
        actual_flow_data = actual_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_flow_data,
            cmap="Blues",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Actual Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Flow Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_flow.png")
        plt.close()
        # Predicted Flow
        predicted_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_flow")
        predicted_flow_data = predicted_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_flow_data,
            cmap="Greens",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Predicted Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Flow Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_flow.png")
        plt.close()


    def plot_ctm(self,
                       data_file_name: str,
                       hash_params: str,
                       hash_geo: str,
                       traffic_model: str,
                       params: Optional[tuple] = None):
        """
        Plots the error in CTM.
        Args:
            data_file_name (str): The name of the file to plot.
            hash_params (str): The hash of the parameters.
            hash_geo (str): The hash of the geo.
            traffic_model (str): The name of the traffic model.
            params (tuple, optional): Parameters to save with the error. Defaults to None.
        """
        average_error = 0
        n = 0
        file_name = f"{self.cache_dir}/{traffic_model}/{data_file_name}_{hash_geo}_{hash_params}.json"
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File not found: {file_name}")

        try:
            # Try with increased schema length
            data = pl.read_json(file_name, infer_schema_length=1000)
        except Exception:
            # Manual fallback for complex nested JSON
            import json
            with open(file_name, 'r') as f:
                json_data = json.load(f)
            
            # Flatten the nested structures if needed
            flattened_data = []
            for record in json_data:
                flat_record = {}
                for key, value in record.items():
                    if isinstance(value, (list, dict)):
                        # Convert complex types to string for visualization
                        if isinstance(value, list):
                            flat_record[key] = value
                        elif isinstance(value, dict):
                            v = dict(sorted(value.items(), key=lambda x: x[0]))
                            flat_record[key] = list(v.values())
                        
                    else:
                        flat_record[key] = value
                flattened_data.append(flat_record)
            
            data = pl.DataFrame(flattened_data, strict=False)
        
                
        data = data.filter(pl.col("link_id") != 5) # Filter out link_id 5
        cell_length = self._get_cell_length(hash_geo)
        data = data.with_columns(
            pl.col("link_id")
            .cast(pl.Int64)
            .map_elements(lambda link_id: list(cell_length.get(link_id, {}).values()))
            .alias("cell_lengths")
        )
        
        data = data.with_columns(
            pl.struct("new_occupancy", "cell_lengths")
            .map_elements(lambda x: np.array(x["new_occupancy"]) / np.array(x["cell_lengths"]), return_dtype=pl.List(pl.Float64))
            .alias("new_densities")
        )
        data = data.with_columns(
            pl.struct("next_occupancy", "cell_lengths")
            .map_elements(lambda x: np.array(x["next_occupancy"]) / np.array(x["cell_lengths"]), return_dtype=pl.List(pl.Float64))
            .alias("next_densities")
        )
        data = data.with_columns(
            pl.struct(["new_densities", "next_densities"])
            .map_elements(lambda x: (np.array(x["new_densities"]) - np.array(x["next_densities"])) ** 2)
            .alias("squared_error")
        )

        error_info = data.select(
            ["link_id", "trajectory_time", "squared_error", "next_occupancy", "new_occupancy", "cell_lengths"]
        )

        # Prepare a list to hold all error data for the combined heatmap
        all_rmse_data = []

        # Calculate min and max for consistent colormap scaling
        all_errors_flat = []
        for row in error_info.iter_rows(named=True):
            all_errors_flat.extend(row["squared_error"])
        
        all_errors_flat = [e for e in all_errors_flat if e is not None] # Filter out None values

        actual_max = float("-inf")
        actual_min = float("inf")

        predicted_max = float("-inf")
        predicted_min = float("inf")
        all_rmse_data = []
        average_error = 0
        average_flow_error = 0
        n = 0
        actual_min, actual_max = float("inf"), float("-inf")
        predicted_min, predicted_max = float("inf"), float("-inf")
        predicted_min_flow, predicted_max_flow = float("inf"), float("-inf")
        for row in tqdm(data.iter_rows(named=True), desc="Collecting error data for all links"):
            link_id = int(row["link_id"])
            trajectory_time = row["trajectory_time"]
            new_densities = row["new_densities"]
            next_density = row["next_densities"]
            inflow = row["inflow"]
            outflow = row["new_outflow"]
            actual_outflow = row["actual_outflow"]
            # print(inflow, outflow, actual_outflow)
            if isinstance(inflow, dict):
                actual_outflow = list(dict(list(sorted(actual_outflow.items(), key=lambda x: x[0]))).values())
            # print()
            # print()
            # print()
            # print()
            # print(actual_data)
            for i in range(len(next_density)):
                actual_density = next_density[i]
                predicted_density = max(new_densities[i], 0)
                squared_error = (actual_density - predicted_density) ** 2
                squared_flow_error = abs(actual_outflow[i] - outflow[i])
                all_rmse_data.append({
                    "link_id": link_id,
                    "trajectory_time": trajectory_time,
                    "squared_error": squared_error,
                    "actual_cell_density": actual_density,
                    "predicted_cell_density": predicted_density,
                    "cell_id": i + 1,
                    "link_cell_id": f"link {link_id} cell {i+1}",
                    "actual_flow": actual_outflow[i],
                    "predicted_flow": outflow[i],
                    "flow_error": squared_flow_error
                })
                # print(squared_error)
                average_error += squared_error
                average_flow_error += squared_flow_error
                n += 1

                actual_min = min(actual_min, actual_density)
                actual_max = max(actual_max, actual_density)
                predicted_min = min(predicted_min, predicted_density)
                predicted_max = max(predicted_max, predicted_density)
                predicted_min_flow = min([predicted_min_flow, actual_outflow[i], outflow[i]])
                predicted_max_flow = max(predicted_max_flow, actual_outflow[i], outflow[i])
        if not all_rmse_data:
                print("No error data to plot.")
                return
        # self.max_density = max(self.max_density, predicted_max)
        # self.min_density = min(self.min_density, predicted_min)
        # self.max_flow = max(self.max_flow, predicted_max_flow)
        # self.min_flow = min(self.min_flow, predicted_min_flow)
        df = pd.DataFrame(all_rmse_data)
        sorted_cols = sorted(df["link_cell_id"].unique(), key=lambda x: (int(x.split()[1]), int(x.split()[3])))

        figure_path = f"{self.cache_dir}/results/{self.get_base_name_without_extension(file_name)}/{traffic_model}/"
        os.makedirs(figure_path, exist_ok=True)

        # --- Error Heatmap ---
        error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="squared_error")
        error_data = error_data[sorted_cols]
        plt.figure(figsize=(15, 8))

        ax = sns.heatmap(
            error_data,
            cmap="Reds",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Density Error ${\frac{Veh}{m}}^2$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, error_data)
        plt.title(f"Error Heatmap for All Links ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
       #plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "error_density.png")
        plt.close()

        # --- Actual Density Heatmap ---
        actual_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_cell_density")
        actual_data = actual_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_data,
            cmap="Blues",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Actual Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Density Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        #plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_density.png")
        plt.close()

        # --- Predicted Density Heatmap ---
        predicted_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_cell_density")
        predicted_data = predicted_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_data,
            cmap="Greens",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Predicted Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Density Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        #plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_density.png")
        plt.close()
        
        # --- Save error if params provided ---
        if params is not None:
            if traffic_model not in self.errors:
                self.errors[traffic_model] = {}
            if traffic_model not in self.errors_flow:
                self.errors_flow[traffic_model] = {}
            str_key = str(params)
            self.errors[traffic_model][str_key] = math.sqrt(average_error / n)
            self.errors_flow[traffic_model][str_key] = average_flow_error / n
            self.save_errors()

        # Flow
        flow_error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="flow_error")

        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            flow_error_data,
            vmin=self.min_flow,
            vmax=self.max_flow,
            cmap="Reds",
            cbar_kws={'label': r'Flow Error $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Flow Error Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "flow_error.png")
        plt.close()
        

        # Actual Flow
        actual_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_flow")
        actual_flow_data = actual_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_flow_data,
            cmap="Blues",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Actual Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Flow Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
       #plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_flow.png")
        plt.close()
        # Predicted Flow
        predicted_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_flow")
        predicted_flow_data = predicted_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_flow_data,
            cmap="Greens",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Predicted Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Flow Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_flow.png")
        plt.close()

    
    
    def plot_ltm_link(self, rows, recording):
        """Plot the link quantities emitted by the current LTM implementation."""
        if not rows:
            raise ValueError("No LTM link results to plot")
        frame = pd.DataFrame({
            "link_id": [row["link_id"] for row in rows],
            "observed_density": [row["next_occupancy"] * 1000 / row["link_length_m"] for row in rows],
            "predicted_density": [row["new_occupancy"] * 1000 / row["link_length_m"] for row in rows],
            "observed_flow": [downstream_outflow(row["actual_outflow"]) for row in rows],
            "predicted_flow": [row["new_outflow"] for row in rows],
        })
        figure_path = f"{self.cache_dir}/results/{recording}/LTM/"
        os.makedirs(figure_path, exist_ok=True)
        terminal_link = frame["link_id"].max()
        if not (frame.loc[frame["link_id"] == terminal_link, "observed_flow"] > 0).any():
            flow_frame = frame[frame["link_id"] != terminal_link]
        else:
            flow_frame = frame
        for metric, label, unit in (("density", "Link density", "veh/km"),
                                    ("flow", "Downstream flow", "veh/h")):
            metric_frame = flow_frame if metric == "flow" else frame
            if metric_frame.empty:
                continue
            observed = metric_frame[f"observed_{metric}"]
            predicted = metric_frame[f"predicted_{metric}"]
            sample = metric_frame.iloc[::max(1, len(metric_frame) // 20000)]
            upper = max(observed.max(), predicted.max())
            fig, ax = plt.subplots(figsize=(8, 8))
            for link, group in sample.groupby("link_id"):
                ax.scatter(group[f"observed_{metric}"], group[f"predicted_{metric}"],
                           s=3, alpha=0.15, label=f"Link {link}")
            ax.plot([0, upper], [0, upper], color="black", linewidth=1)
            ax.set(xlabel=f"Observed {label.lower()} ({unit})",
                   ylabel=f"Predicted {label.lower()} ({unit})",
                   title=f"LTM {label.lower()}: {recording}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figure_path + f"{metric}_observed_vs_predicted.png", dpi=180)
            plt.close(fig)

    def plot_ltm(self,
                       data_file_name,
                       hash_params: str,
                       hash_geo: str,
                       traffic_model: str,
                       params: Optional[tuple] = None):
        """
        Plotting the error in LTM.
        Args:
            data_file_name (str): The name of the file to plot.
            hash_params (str): The hash of the parameters.
            hash_geo (str): The hash of the geo.
            traffic_model (str): The name of the traffic model.
        """
        average_error = 0
        n = 0
        file_name = f"{self.cache_dir}/{traffic_model}/{data_file_name}_{hash_geo}_{hash_params}.json"
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File not found: {file_name}")
        with open(file_name, encoding="utf-8") as source:
            rows = json.load(source)
        if rows and "new_occupancy" in rows[0]:
            self.plot_ltm_link(rows, data_file_name)
            return

        try:
            # Try with increased schema length
            data = pl.read_json(file_name, infer_schema_length=1000)
        except Exception:
            # Manual fallback for complex nested JSON
            with open(file_name, 'r') as f:
                json_data = json.load(f)
            
            # Flatten the nested structures if needed
            flattened_data = []
            for record in json_data:
                flat_record = {}
                for key, value in record.items():
                    if isinstance(value, (list, dict)):
                        # Convert complex types to string for visualization
                        if isinstance(value, list):
                            flat_record[key] = value
                        elif isinstance(value, dict):
                            v = dict(sorted(value.items(), key=lambda x: x[0]))
                            flat_record[key] = list(v.values())
                    else:
                        flat_record[key] = value
                flattened_data.append(flat_record)
            
            data = pl.DataFrame(flattened_data, strict=False)
        
        data = data.filter(pl.col("link_id") != 5) # Filter out link_id 5
        groups_all_zero = (
            data.group_by(["link_id", "cell_id"])
            .agg(pl.col("k").max().alias("max_k"))
            .filter(pl.col("max_k") == 0)
            .select(["link_id", "cell_id"])
        )

        # Step 3: Remove these groups from the main data
        data = data.join(groups_all_zero, on=["link_id", "cell_id"], how="anti")
        cell_length = self._get_cell_length(hash_geo)
        data = data.with_columns(
            pl.col("link_id")
            .cast(pl.Int64)
            .map_elements(lambda link_id: list(cell_length.get(link_id, {}).values()))
            .alias("cell_lengths")
        )
        
        data = data.with_columns(
            pl.struct("next_occupancy", "cell_lengths")
            .map_elements(lambda x: ((np.array(x["next_occupancy"]) / np.array(x["cell_lengths"])) * Units.PER_M), return_dtype=pl.List(pl.Float64))
            .alias("next_densities")
        )
        


        all_rmse_data = []
        average_error = 0
        average_flow_error = 0
        n = 0
        for row in tqdm(data.iter_rows(named=True), desc="Collecting error data for all links"):
            link_id = int(row["link_id"])
            trajectory_time = row["trajectory_time"]
            outflow = row["q"]
            actual_outflow = row["next_q"]
            cell_id = row["cell_id"]
            link_id = row["link_id"]
            actual_density = row["next_k"] * Units.PER_KM
            actual_density = actual_density.to(Units.PER_M).value
            predicted_density = row["k"] * Units.PER_KM
            predicted_density = predicted_density.to(Units.PER_M).value
            squared_error = (actual_density - predicted_density) ** 2
            squared_flow_error = abs(outflow - actual_outflow)
            all_rmse_data.append({
                "trajectory_time": trajectory_time,
                "squared_error": squared_error,
                "actual_cell_density": actual_density,
                "predicted_cell_density": predicted_density,
                "cell_id": cell_id,
                "link_id": link_id,
                "link_cell_id": f"link {link_id} cell {cell_id}",
                "actual_flow": actual_outflow,
                "predicted_flow": outflow,
                "flow_error": squared_flow_error
            })
            average_error += squared_error
            average_flow_error += squared_flow_error
            n += 1

        if not all_rmse_data:
                print("No error data to plot.")
                return
        
        df = pd.DataFrame(all_rmse_data)

        sorted_cols = sorted(df["link_cell_id"].unique(), key=lambda x: (int(float(x.split()[1])), int(float(x.split()[3]))))

        figure_path = f"{self.cache_dir}/results/{self.get_base_name_without_extension(file_name)}/{traffic_model}/"
        os.makedirs(figure_path, exist_ok=True)

        # --- Error Heatmap ---
        error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="squared_error")
        error_data = error_data[sorted_cols]
        plt.figure(figsize=(15, 8))

        ax = sns.heatmap(
            error_data,
            cmap="Reds",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Density Error ${\frac{Veh}{m}}^2$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, error_data)
        plt.title(f"Error Heatmap for All Links ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "error_density.png")
        plt.close()

        # --- Actual Density Heatmap ---
        actual_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_cell_density")
        actual_data = actual_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_data,
            cmap="Blues",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Actual Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Density Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        # plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_density.png")
        plt.close()

        # --- Predicted Density Heatmap ---
        predicted_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_cell_density")
        predicted_data = predicted_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_data,
            cmap="Greens",
            vmin=self.min_density,
            vmax=self.max_density,
            cbar_kws={'label': r'Predicted Density $(Veh/m)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Density Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        # plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_density.png")
        plt.close()
        
        # --- Save error if params provided ---
        if params is not None:
            if traffic_model not in self.errors:
                self.errors[traffic_model] = {}
            if traffic_model not in self.errors_flow:
                self.errors_flow[traffic_model] = {}
            str_key = str(params)
            self.errors[traffic_model][str_key] = math.sqrt(average_error / n)
            self.errors_flow[traffic_model][str_key] = average_flow_error / n
            self.save_errors()

        # Flow
        flow_error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="flow_error")

        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            flow_error_data,
            vmin=self.min_flow,
            vmax=self.max_flow,
            cmap="Reds",
            cbar_kws={'label': r'Flow Error $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Flow Error Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        # plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "flow_error.png")
        plt.close()
        

        # Actual Flow
        actual_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_flow")
        actual_flow_data = actual_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            actual_flow_data,
            cmap="Blues",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Actual Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Actual Flow Heatmap ({traffic_model})", fontsize=24)
        #tick_positions = np.arange(0, len(yticks), 50)
        #tick_labels = [yticks[i] for i in tick_positions]
        # plt.yticks(ticks=tick_positions, labels=tick_labels, rotation=0)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "actual_flow.png")
        plt.close()
        # Predicted Flow
        predicted_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_flow")
        predicted_flow_data = predicted_flow_data[sorted_cols]
        plt.figure(figsize=(15, 8))
        ax = sns.heatmap(
            predicted_flow_data,
            cmap="Greens",
            vmin=self.min_flow,
            vmax=self.max_flow,
            cbar_kws={'label': r'Predicted Flow $(Veh/hr)$'}
        )
        plt.xlabel("")
        self.format_colorbar(ax, actual_data)
        plt.title(f"Predicted Flow Heatmap ({traffic_model})", fontsize=24)
        plt.xlabel("")
        plt.ylabel("Trajectory Time (s)", fontsize=21)
        plt.xticks(rotation=45, ha='right', fontsize=19)
        plt.tight_layout()
        plt.savefig(figure_path + "predicted_flow.png")
        plt.close()








    def get_base_name_without_extension(self, file_name: str):
        """
        Get the base name of the file without extension.

        Args:
            file_name (str): The name of the file.

        Returns:
            str: The base name of the file without extension.
        """
        return os.path.splitext(os.path.basename(file_name))[0]

    def plot_error_pw(
            self,
            data_file_name: str,
            hash_params: str,
            hash_geo: str,
            traffic_model: str,
            params: Optional[tuple] = None
        ):
            # TODO: next_densities is actually next_occupancy. if you go about making this correct you should also
            # take care of pw.py in model folder.
            file_name = f"{self.cache_dir}/{traffic_model}/{data_file_name}_{hash_geo}_{hash_params}.json"
            if not os.path.exists(file_name):
                raise FileNotFoundError(f"File not found: {file_name}")
            with open(file_name, 'r') as f:
                json_data = json.load(f)
                
                # Flatten the nested structures if needed
                flattened_data = []
                for record in json_data:
                    flat_record = {}
                    for key, value in record.items():
                        if isinstance(value, (list, dict)):
                            # Convert complex types to string for visualization
                            if isinstance(value, list):
                                flat_record[key] = value
                            elif isinstance(value, dict):
                                v = dict(sorted(value.items(), key=lambda x: x[0]))
                                flat_record[key] = list(v.values())
                            
                        else:
                            flat_record[key] = value
                    flattened_data.append(flat_record)
                data = pl.DataFrame(flattened_data, strict=False)
            
            data = data.filter(pl.col("link_id") != 5)
            data = data.with_columns(
                pl.struct(["next_densities", "cell_lengths"])
                .map_elements(
                    lambda row: (np.array(row["next_densities"]) / np.array(row["cell_lengths"])).tolist(),
                    return_dtype=pl.List(pl.Float64)
                )
                .alias("next_densities")
            ) 

            all_rmse_data = []
            average_error = 0
            average_flow_error = 0
            n = 0
            actual_min, actual_max = float("inf"), float("-inf")
            predicted_min, predicted_max = float("inf"), float("-inf")

            predicted_min, predicted_max = float("inf"), float("-inf")
            predicted_min_flow, predicted_max_flow = float("inf"), float("-inf")
            for row in tqdm(data.iter_rows(named=True), desc="Collecting error data for all links"):
                link_id = int(row["link_id"])
                trajectory_time = row["trajectory_time"]
                new_densities = row["new_densities"]
                next_density = row["next_densities"]
                actual_outflow = row["actual_outflow"]
                if isinstance(actual_outflow, dict):
                    actual_outflow = dict(sorted(actual_outflow.items(), key=lambda x: x[0]))
                    actual_outflow = list(actual_outflow.values())
                
                inflow = row["inflow"]
                if isinstance(inflow, dict):
                    inflow = dict(sorted(inflow.items(), key=lambda x: x[0]))
                    inflow = list(inflow.values())
                outflow = row["outflow"]
                
                for i in range(len(next_density)):
                    actual_density = next_density[i]
                    predicted_density = max(new_densities[i], 0)
                    squared_error = (actual_density - predicted_density) ** 2
                    outflow_i = outflow[i]
                    if outflow_i > 7000:
                        continue
                    actual_outflow_i = actual_outflow[i]
                    if actual_outflow_i > 7000:
                        continue
                    squared_flow_error = abs(actual_outflow_i - outflow_i)
                    
                    all_rmse_data.append({
                        "link_id": link_id,
                        "trajectory_time": trajectory_time,
                        "squared_error": squared_error,
                        "actual_cell_density": actual_density,
                        "predicted_cell_density": predicted_density,
                        "cell_id": i + 1,
                        "link_cell_id": f"link {link_id} cell {i+1}",
                        "actual_flow": actual_outflow_i,
                        "predicted_flow": outflow[i],
                        "flow_error": squared_flow_error
                    })
                    # print(squared_error)
                    average_error += squared_error
                    average_flow_error += squared_flow_error
                    n += 1

                    actual_min = min(actual_min, actual_density)
                    actual_max = max(actual_max, actual_density)
                    predicted_min = min(predicted_min, predicted_density)
                    predicted_max = max(predicted_max, predicted_density)
                    predicted_min_flow = min([predicted_min_flow, actual_outflow_i, outflow_i])
                    predicted_max_flow = max(predicted_max_flow, actual_outflow_i, outflow_i)
            if not all_rmse_data:
                    print("No error data to plot.")
                    return
            # self.max_density = max(self.max_density, predicted_max)
            # self.min_density = min(self.min_density, predicted_min)
            # self.max_flow = max(self.max_flow, predicted_max_flow)
            # self.min_flow = min(self.min_flow, predicted_min_flow)
            df = pd.DataFrame(all_rmse_data)
            sorted_cols = sorted(df["link_cell_id"].unique(), key=lambda x: (int(x.split()[1]), int(x.split()[3])))

            figure_path = f"{self.cache_dir}/results/{self.get_base_name_without_extension(file_name)}/{traffic_model}/"
            os.makedirs(figure_path, exist_ok=True)

            # --- Error Heatmap ---
            error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="squared_error")
            error_data = error_data[sorted_cols]
            plt.figure(figsize=(15, 8))
            ax = sns.heatmap(
                error_data,
                cmap="Reds",
                vmin=self.min_density,
                vmax=self.max_density,
                cbar_kws={'label': r'Density Error ${\frac{Veh}{m}}^2$'}
            )
            self.format_colorbar(ax, error_data)
            plt.title(f"Error Heatmap for All Links ({traffic_model})", fontsize=24)
            plt.xlabel("")
            #plt.xlabel("Link_ID and Cell_ID")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "error_density.png")
            plt.close()

            # --- Actual Density Heatmap ---
            actual_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_cell_density")
            actual_data = actual_data[sorted_cols]
            plt.figure(figsize=(15, 8))
            print(self.min_density, self.max_density)
            ax = sns.heatmap(
                actual_data,
                cmap="Blues",
                vmin=self.min_density,
                vmax=self.max_density,
                cbar_kws={'label': r'Actual Density $(Veh/m)$'}
            )
            self.format_colorbar(ax, actual_data)
            plt.xlabel("")
            plt.title(f"Actual Density Heatmap ({traffic_model})", fontsize=24)
            #plt.xlabel("Link_ID and Cell_ID")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "actual_density.png")
            plt.close()

            # --- Predicted Density Heatmap ---
            predicted_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_cell_density")
            predicted_data = predicted_data[sorted_cols]
            plt.figure(figsize=(15, 8))
            ax = sns.heatmap(
                predicted_data,
                cmap="Greens",
                vmin=self.min_density,
                vmax=self.max_density,
                cbar_kws={'label': r'Predicted Density $(Veh/m)$'}
            )
            self.format_colorbar(ax, actual_data)
            plt.xlabel("")
            plt.title(f"Predicted Density Heatmap ({traffic_model})", fontsize=24)
            #plt.xlabel("Link_ID and Cell_ID")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "predicted_density.png")
            plt.close()

            # --- Save error if params provided ---
            if params is not None:
                if traffic_model not in self.errors:
                    self.errors[traffic_model] = {}
                if traffic_model not in self.errors_flow:
                    self.errors_flow[traffic_model] = {}
                str_key = str(params)
                self.errors[traffic_model][str_key] = math.sqrt(average_error / n)
                self.errors_flow[traffic_model][str_key] = average_flow_error / n
                self.save_errors()

            # Flow
            flow_error_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="flow_error")

            plt.figure(figsize=(15, 8))
            ax = sns.heatmap(
                flow_error_data,
                vmin=self.min_flow,
                vmax=self.max_flow,
                cmap="Reds",
                cbar_kws={'label': r'Flow Error $(Veh/hr)$'}
            )
            self.format_colorbar(ax, actual_data)
            plt.title(f"Flow Error Heatmap ({traffic_model})", fontsize=24)
            plt.xlabel("")
            #plt.xlabel("Link_ID and Cell_ID")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "flow_error.png")
            plt.close()

            # Actual Flow
            actual_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="actual_flow")
            actual_flow_data = actual_flow_data[sorted_cols]
            plt.figure(figsize=(15, 8))
            ax = sns.heatmap(
                actual_flow_data,
                cmap="Blues",
                vmin=self.min_flow,
                vmax=self.max_flow,
                cbar_kws={'label': r'Actual Flow $(Veh/hr)$'}
            )
            self.format_colorbar(ax, actual_data)
            plt.title(f"Actual Flow Heatmap ({traffic_model})", fontsize=24)
            plt.xlabel("")
            #plt.xlabel("Link_ID and Cell_ID")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "actual_flow.png")
            plt.close()
            # Predicted Flow
            predicted_flow_data = df.pivot(index="trajectory_time", columns="link_cell_id", values="predicted_flow")
            predicted_flow_data = predicted_flow_data[sorted_cols]
            plt.figure(figsize=(15, 8))
            ax = sns.heatmap(
                predicted_flow_data,
                cmap="Greens",
                vmin=self.min_flow,
                vmax=self.max_flow,
                cbar_kws={'label': r'Predicted Flow $(Veh/hr)$'}
            )
            self.format_colorbar(ax, actual_data)
            plt.title(f"Predicted Flow Heatmap ({traffic_model})", fontsize=24)
            #plt.xlabel("Link_ID and Cell_ID")
            plt.xlabel("")
            plt.ylabel("Trajectory Time (s)", fontsize=21)
            plt.xticks(rotation=45, ha='right', fontsize=19)
            plt.tight_layout()
            plt.savefig(figure_path + "predicted_flow.png")
            plt.close()


        
        

    def plot(self,
             data_file_name: str,
            hash_params: str,
            hash_geo: str,
            traffic_model: str,
            params: Optional[tuple] = None):
        """
        Plotting the data
        """
        if traffic_model == "LTM":
            self.plot_ltm(
                data_file_name=data_file_name,
                hash_params=hash_params,
                hash_geo=hash_geo,
                traffic_model=traffic_model,
                params=params
            )
        elif traffic_model == "CTM":
            self.plot_ctm(
                data_file_name=data_file_name,
                hash_params=hash_params,
                hash_geo=hash_geo,
                traffic_model=traffic_model,
                params=params
            )
        elif traffic_model == "PointQueue" or traffic_model == "SpatialQueue":
            self.plot_point_queue_spatial_queue(
                data_file_name=data_file_name,
                hash_params=hash_params,
                hash_geo=hash_geo,
                traffic_model=traffic_model,
                params=params
            )
            # self.plot_actual_predicted_point_queue_spatial_queue(
            #     data_file_name=data_file_name,
            #     hash_params=hash_params,
            #     hash_geo=hash_geo,
            #     traffic_model=traffic_model,
            # )
        elif traffic_model == "PW":
            self.plot_error_pw(
                data_file_name=data_file_name,
                hash_params=hash_params,
                hash_geo=hash_geo,
                traffic_model=traffic_model,
                params=params
            )
        else:
            raise ValueError(f"Traffic model {traffic_model} not supported")
    
    def animation(self, file_name: str):
        """
        Animation of the data
        """
        df = pd.read_csv(file_name)
        df = df[df["track_id"] == 70]
        fig, ax = plt.subplots()
        scatter = ax.scatter([], [])
        x_min, x_max = df["lon"].min(), df["lon"].max()
        y_min, y_max = df["lat"].min(), df["lat"].max()
        if x_min == x_max:
            x_min -= 0.0001
            x_max += 0.0001
        if y_min == y_max:
            y_min -= 0.0001
            y_max += 0.0001

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        unique_times = df["trajectory_time"].unique()
        # sort the times
        unique_times.sort()
        unique_times = unique_times[(unique_times>40) & (unique_times<60)]
        unique_times = unique_times.tolist()
        print("Starting animation with ", len(unique_times), "frames.")
        unique_times = unique_times[::1]
        def update(frame_index):
            current_time = unique_times[frame_index]
            frame = df[df["trajectory_time"] == current_time]
            print(frame["link_id"].values[0], frame["cell_id"].values[0], frame["lon"].values[0], frame["lat"].values[0], current_time)  
            x = frame["lon"]
            y = frame["lat"]
            scatter.set_offsets(np.c_[x, y])
            ax.set_title(f"Time: {current_time}")
            
            return scatter,
        ani = FuncAnimation(fig, update, frames=len(unique_times), blit=True)

        ani.save("animation.gif", writer='imagemagick', fps=5)
        print("Animation saved as 'animation.gif'.")

    def plot_trajectory(
            self,
            data_file_name: str,
            hash_geo: str,
            min_time: Optional[float] = None,
            max_time: Optional[float] = None
    ):
        """
        Plotting the trajectory of the vehicles.
        """
        file_name = f"{self.cache_dir}/{data_file_name}_vehicle_on_corridor_{hash_geo}.csv"
        if not os.path.exists(file_name):
            raise FileNotFoundError(f"File not found: {file_name}")
        df = pd.read_csv(file_name)
        geo_loader = self._get_geo_loader(hash_geo)
        links = geo_loader.get_links()
        
        df = df[df["trajectory_time"] >= min_time] if min_time is not None else df
        df = df[df["trajectory_time"] <= max_time] if max_time is not None else df
        df = df[df["distance_from_cell"] <= 100]
        print(f"Plotting trajectory for {len(df)} vehicles.")
        
        print("Sorting the dataframe by trajectory time and loc.")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        distance_passed = 0.0
        print("Plotting the trajectory of the vehicles.")
        links = dict(sorted(links.items(), key=lambda x: x[0]))  # sort links by id
        add_link_distance = {}
        # Plot link boundaries without duplicating legend entries
        first_boundary = True
        for link_id, link in links.items():
            add_link_distance[link_id] = distance_passed
            distance_passed += link.get_length().value
            if first_boundary:
                ax.axhline(y=distance_passed, color='r', linestyle='--', linewidth=2, label="Link boundary")
                first_boundary = False
            else:
                ax.axhline(y=distance_passed, color='r', linestyle='--', linewidth=2)
        print("Distance passed:", distance_passed)
        ax.set_xlabel("Trajectory Time (s)")
        ax.set_ylabel("Distance (m)")
        ax.set_title("Trajectory of Vehicles")
        ax.set_xlim(df["trajectory_time"].min(), df["trajectory_time"].max())
        ax.set_ylim(0, distance_passed + 100)
        df["loc"] = df.apply(
            lambda row: GEOD.inv(
                row["lon"], row["lat"],
                links[row["link_id"]].get_from().x,
                links[row["link_id"]].get_from().y
            )[2] + add_link_distance[row["link_id"]],  # only get the distance
            axis=1
        )
        df = df.sort_values(by=["trajectory_time", "loc"])
        ax.plot(df["trajectory_time"], df["loc"], marker='o', linestyle='-', markersize=0.1, linewidth=0.01, label="Vehicle Trajectory")
        vehicle_line = mlines.Line2D([], [], color='steelblue', linewidth=1.5, label='Vehicle Trajectory')
        link_boundary_line = mlines.Line2D([], [], color='red', linestyle='--', linewidth=2, label='Link boundary')
        ax.legend(handles=[link_boundary_line, vehicle_line])
        figure_path = f"{self.cache_dir}/results/{self.get_base_name_without_extension(file_name)}/"
        if not os.path.exists(figure_path):
            os.makedirs(figure_path)
        plt.ylim([0, 600])
        plt.savefig(figure_path + "trajectory_plot.png")
        plt.close()

    def save_errors(self):
        """
        Save the errors.
        """
        all_errors_path = f"{self.cache_dir}/all_errors.json"
        with open(all_errors_path, "w") as f:
            json.dump(self.errors, f, indent=4)
        all_errors_flow_path = f"{self.cache_dir}/all_errors_flow.json"
        with open(all_errors_flow_path, "w") as f:
            json.dump(self.errors_flow, f, indent=4)


    def plot_all(self):
        """
        Plot all the existing models results.
        """
        for folder in os.listdir(self.cache_dir):
            # If the first characters of the folder name are capital letters, it is a traffic model
            if folder[0].isupper():
                # if folder != "LTM":
                #     continue
                traffic_model = folder
                for file_name in os.listdir(f"{self.cache_dir}/{traffic_model}"):
                    if file_name.endswith(".json") and not file_name.endswith(".version.json"):
                        # if "5d869d64be442945aa8ebd2014007dc8" not in file_name:
                        #     continue
                        
                        data_file_name = "_".join(file_name.split("_")[:4])
                        hash_geo = file_name.split("_")[4].split(".")[0]
                        hash_params = file_name.split("_")[5].split(".")[0]
                        with open(f"{self.cache_dir}/params/{hash_params}.json", "r") as f:
                            params = json.load(f)
                            free_flow_speed = float(params["free_flow_speed"].split(" ")[0])
                            wave_speed = float(params["wave_speed"].split(" ")[0])
                            dt = float(params["dt"].split(" ")[0])
                            jam_density_link = float(params["jam_density_link"].split(" ")[0])
                            q_max = float(params["q_max"].split(" ")[0])

                        self.plot(
                            data_file_name=data_file_name,
                            hash_params=hash_params,
                            hash_geo=hash_geo,
                            traffic_model=traffic_model,
                            params=(free_flow_speed, wave_speed, dt, jam_density_link, q_max)
                        )
        with open(f"{self.cache_dir}/maxes_mins.json", "w") as f:
            json.dump({
                "max_density": self.max_density,
                "min_density": self.min_density,
                "max_flow": self.max_flow,
                "min_flow": self.min_flow
            }, f, indent=4)
    def plot_fundamental_diagram(self):
        """
        Plot the fundamental diagram.
        """
        folder = f"{self.cache_dir}/params"
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Folder not found: {folder}")
        
        plt.figure(figsize=(12, 7), dpi=300)  # higher resolution and larger figure
        color_map = cm.get_cmap('tab20')  # or 'Set1', 'hsv', etc.
        param_files = [f for f in os.listdir(folder) if f.endswith(".json")]
        np.random.seed(40)  # for reproducibility
        param_files = np.random.choice(param_files, size=8, replace=False)
        colors = color_map(np.linspace(0, 1, len(param_files)))

        for i, file_name in enumerate(param_files):
            with open(f"{folder}/{file_name}", "r") as f:
                params = json.load(f)
                free_flow_speed = float(params["free_flow_speed"].split(" ")[0]) * Units.KM_PER_HR
                wave_speed = float(params["wave_speed"].split(" ")[0]) * Units.KM_PER_HR
                jam_density_link = float(params["jam_density_link"].split(" ")[0]) * Units.PER_KM
                q_max = float(params["q_max"].split(" ")[0]) * Units.PER_HR

                x_intercept_ffs = (q_max / free_flow_speed).to(Units.PER_KM).value
                x_intercept_ws = (((jam_density_link * wave_speed) - q_max) / wave_speed).to(Units.PER_KM).value
                last_x = jam_density_link.to(Units.PER_KM).value
                y_intercept = q_max.to(Units.PER_HR).value
                label = rf"$u_f$: {free_flow_speed.to(Units.KM_PER_HR).value:.1f} $\frac{{\mathrm{{km}}}}{{\mathrm{{hr}}}}$, " \
                rf"$w$: {wave_speed.to(Units.KM_PER_HR).value:.1f} $\frac{{\mathrm{{km}}}}{{\mathrm{{hr}}}}$, " \
                rf"$K_j$: {jam_density_link.to(Units.PER_KM).value:.1f} $\frac{{\mathrm{{veh}}}}{{\mathrm{{km}}}}$, " \
                rf"$Q_{{\max}}$: {q_max.to(Units.PER_HR).value:.1f} $\frac{{\mathrm{{veh}}}}{{\mathrm{{hr}}}}$"
                # Plot the free-flow segment with the label
                plt.plot([0, x_intercept_ffs], [0, y_intercept], color=colors[i], linewidth=1.5, label=label)

                # Plot the congested side
                if x_intercept_ws < x_intercept_ffs:
                    # Triangle FD
                    plt.plot([x_intercept_ffs, last_x], [y_intercept, 0], color=colors[i], linewidth=1.5)
                else:
                    # Trapezoidal FD
                    plt.plot([x_intercept_ffs, x_intercept_ws], [y_intercept, y_intercept], color=colors[i], linewidth=1.5)
                    plt.plot([x_intercept_ws, last_x], [y_intercept, 0], color=colors[i], linewidth=1.5)
        
        # === Axis labels with LaTeX formatting ===
        plt.xlabel(r"$K$ (jam density) $\left(\frac{\mathrm{veh}}{\mathrm{km}}\right)$", fontsize=21)
        plt.ylabel(r"$Q_{\max}$ $\left(\frac{\mathrm{veh}}{\mathrm{hr}}\right)$", fontsize=21)
        plt.title("Fundamental Diagrams", fontsize=24)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.legend(loc='upper left', fontsize=10)

        # Optional: save in higher-quality formats
        output_path = f"{self.cache_dir}/results/fundamental_diagram"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path + ".png", dpi=300)
        plt.savefig(output_path + ".pdf", dpi=300)
        plt.close()

    def get_max_mins(self):
        """
        Get the max and min values of the errors.
        """
        min_flow = float("inf")
        max_flow = float("-inf")
        min_density = float("inf")
        max_density = float("-inf")
        for folder in os.listdir(self.cache_dir):
            # If the first characters of the folder name are capital letters, it is a traffic model
            if folder[0].isupper():
                traffic_model = folder
                for file_name in os.listdir(f"{self.cache_dir}/{traffic_model}"):
                    if file_name.endswith(".json") and not file_name.endswith(".version.json"):
                        data_file_name = "_".join(file_name.split("_")[:4])
                        hash_geo = file_name.split("_")[4].split(".")[0]
                        hash_params = file_name.split("_")[5].split(".")[0]
                        file_name = f"{self.cache_dir}/{traffic_model}/{data_file_name}_{hash_geo}_{hash_params}.json"

                        with open(file_name, "r") as f:
                            data = json.load(f)
    def plot_sensitivity(self):
        """
        Plot senstivity analysis results.
        """            

        all_errors_path = f"{self.cache_dir}/all_errors.json"
        if not os.path.exists(all_errors_path):
            raise FileNotFoundError(f"File not found: {all_errors_path}")
        
        with open(all_errors_path, "r") as f:
            errors = json.load(f)
        
        traffic_models = list(errors.keys())
        data_dict = {
            "traffic_models": [],
            "error": [],
            "u_f": [],
            "w": [],
            "K_j": [],
            "Q": [],
        }
        for i, traffic_model in enumerate(traffic_models):
            model_errors = errors[traffic_model]
            if not model_errors:
                continue
            for params, value in model_errors.items():
                params = params.replace("(", "").replace(")", "")
                params_list = params.split(", ")
                params_list = [float(p.replace("'", "")) for p in params_list]
                free_flow_speed, wave_speed, dt, jam_density_link, q_max = params_list
                data_dict["traffic_models"].append(traffic_model)
                data_dict["error"].append(value)
                data_dict["u_f"].append(free_flow_speed)
                data_dict["w"].append(wave_speed)
                data_dict["K_j"].append(jam_density_link)
                data_dict["Q"].append(q_max)
        df = pd.DataFrame(data_dict)
        params = ["u_f", "w", "K_j", "Q"]
        units = {
            "u_f": r"\frac{Km}{hr}",
            "w": r"\frac{Km}{hr}",
            "K_j": r"\frac{veh}{km}",
            "Q": r"\frac{veh}{hr}"
        }

        # cmap
        color_map = cm.get_cmap('tab20')
        colors = color_map(np.linspace(0, 1, df["traffic_models"].nunique()))
        colors = dict(zip(df["traffic_models"].unique(), colors))
        for param in params:
            grouped = df.groupby(param)
            
            for name, group in grouped:
                second_grouped = group.groupby("traffic_models")
                x_params = [p for p in params if p != param]
                x_params = sorted(x_params)
                plt.figure(figsize=(20, 6), dpi=300)
                
                for second_name, second_group in second_grouped:
                    # Build the x-axis label by excluding the current param
                    if second_name == "SpatialQueue":
                        linewidth = 3
                    else:
                        linewidth = 8
                    print(second_group)
                    second_group = second_group.sort_values(by=x_params)
                    print(second_group)
                    # Create a string label for each row combining the other parameters
                    x = []
                    prev_values = [None, None, None]
                    for index, row in second_group.iterrows():
                        values = [row[x_params[0]], row[x_params[1]], row[x_params[2]]]
                        lines = []
                        for i, v in enumerate(values):
                            if v == prev_values[i]:
                                lines.append("----")  # blank out repeated values
                            else:
                                if str(v).endswith(".0"):
                                    lines.append(str(int(v)))
                                else:
                                    lines.append(str(v))
                                prev_values[i] = v
                        x_label = "\n".join(reversed(lines))
                        x.append(x_label)
                        # x.append((first_item + second_item + third_item).strip(","))
                    print(x)
                    y = second_group["error"]
                    # plt.ylim([0, 0.07])
                    x_indices = np.arange(len(x))
                    plt.scatter(x_indices, y, linestyle='-', label=f"{second_name}", linewidth=linewidth, color=colors[second_name], alpha=0.8)
                    plt.xticks(ticks=x_indices, labels=x, rotation=0, ha='center', fontsize=17)
                plt.ylabel("Density RMSE (veh/m)", fontsize=24)
                plt.yticks(fontsize=17)
                xlabel = ", ".join([f"${p}$ (${units[p]})$" for p in x_params])
                plt.xlabel(f"{xlabel}", fontsize=24)
                plt.title(fr"${param}$ ({name} ${units[param]}$)", fontsize=24, pad=20)
                plt.xticks(rotation=0, ha='right', fontsize=21)
                plt.grid()
                plt.legend()
                plt.tight_layout()
                if param == "K_j":
                    naming = "K_"
                elif param == "Q":
                    naming = "q_\\{max}"
                else:
                    naming = param
                output_path = f"{self.cache_dir}/sensitivity/{param}_{name}.png"
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                plt.savefig(output_path, dpi=300)
                plt.close()


        df.to_csv(f"{self.cache_dir}/sensitivity/sensitivity_analysis.csv", index=False)
        groupby_model = df.groupby("traffic_models")
        plt.figure(figsize=(15, 7), dpi=300)

        for name, group in groupby_model:
            group = group.sort_values(by=params)
            print(name)
            if name == "SpatialQueue":
                linewidth = 3
            else:
                linewidth = 8
            x_labels = group[params[0]].astype(str) + ", " + \
                    group[params[1]].astype(str) + ", " + \
                    group[params[2]].astype(str) + ", " + \
                    group[params[3]].astype(str)
            x_indices = np.arange(len(x_labels))  # Now matches this group's size
            y = group["error"].values  # Make sure it's a NumPy array

            plt.scatter(x_indices, y, linestyle='-', label=name, linewidth=linewidth, color=colors[name], alpha=0.8) # type: ignore

        # Use ticks from the largest group (or just the last one, assuming all equal)
        max_labels = 20
        step = max(1, len(x_labels) // max_labels)
        tick_positions = x_indices[::step]
        tick_labels = x_labels.tolist()[::step]

        plt.xticks(ticks=tick_positions, labels=tick_labels, rotation=45, ha='right', fontsize=21)
        
        xlabel = ", ".join([f"${p}$ (${units[p]})$" for p in params])
        plt.xlabel(xlabel, fontsize=24)
        plt.ylabel("Error", fontsize=24)
        plt.grid()
        plt.title("Sensitivity Analysis",  fontsize=19)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{self.cache_dir}/sensitivity/sensitivity_analysis_all.png", dpi=300)
        plt.close()

    def plot_actuals(self, data_actuals, recording=None):
        """
        Process actual tasks from the data.
        """
        df = pl.DataFrame(data_actuals, infer_schema_length=None)
        df = df.with_columns(
            pl.col("link_id").cast(pl.Int32),
            pl.col("trajectory_time").cast(pl.Float64),
            pl.col("q_cell").cast(pl.Float64),
            pl.col("k_cell").cast(pl.Float64)
        )
        df = df.sort(by=["link_id", "trajectory_time"])
        groups = df.group_by(["link_id", "cell_id"])
        output_dir = f"{self.cache_dir}/results/actuals"
        if recording:
            output_dir = os.path.join(output_dir, recording)
        os.makedirs(output_dir, exist_ok=True)
        length_groups = len(df.select(["link_id", 'cell_id']).unique())
        for name, group in tqdm(groups, desc="Plotting actuals", total=length_groups):
            link_id = name[0]
            cell_id = name[1]
            group = group.sort("trajectory_time")
            densities = group["k_cell"].to_list()
            flows = group["q_cell"].to_list()
            if len(densities) < 10:
                continue
            valid = True
            if len(set(densities)) < 2 or len(set(flows)) < 2:
                valid = False
            if any([d is None for d in densities]) or any([f is None for f in flows]):
                valid = False
            if valid:
                for status, label, color in ((0, "Inferred red", "red"), (1, "Inferred green", "green"), (None, "Unknown", "gray")):
                    phase_rows = group.filter(pl.col("tl_status") == status) if status is not None else group.filter(pl.col("tl_status").is_null())
                    if phase_rows.height:
                        plt.scatter(phase_rows["k_cell"], phase_rows["q_cell"], s=20, c=color, alpha=0.2, label=label)
            plt.xlabel("Density (veh/km)")
            plt.ylabel("Flow (veh/hr)")
            plt.title(f"Observed flow-density: link {link_id}, cell {cell_id}", fontsize=24)
            plt.grid()
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"link_{link_id}_{cell_id}.png"))
            plt.close()

    def plot_headways(self):
        """
        Plot headways with x = "linkid_cellid" and y = headway values.
        """
        path = (self.cache_dir +
                "/d1_20181029_0800_0830_headsway_d5d317cde2fa71d6854db361a3a5f83b_623b00c4.json")
        with open(path, "r") as f:
            data = json.load(f)

        space_headways = data["space_headway"]
        time_headways = data["time_headway"]
        space = []
        time = []
        xs, ys = [], []
        for link_id, by_time in space_headways.items():
            for t, by_cell in by_time.items():
                for cell_id, headways in by_cell.items():
                    space.append(np.mean(headways))
                    if link_id in time_headways:
                        if t in time_headways[link_id]:
                            if cell_id in time_headways[link_id][t]:
                                time.append(np.mean(time_headways[link_id][t][cell_id]))
                            else:
                                time.append(0)
                        else:
                            time.append(0)
                    else:
                        time.append(0)
                    
        space = np.array(space)
        time = np.array(time)
        mask = space < 2
        space = space[mask]
        time = time[mask]
        mask = time < 0.5
        space = space[mask]
        time = time[mask]
        # plot
        plt.figure(figsize=(12, 6))
        plt.scatter(1000/space, 3600/time, alpha=0.6)
        plt.xticks(rotation=90)
        plt.xlabel("Space headway (m)")
        plt.ylabel("Time headway (s)")
        plt.title("Time|Space Headway")
        plt.tight_layout()
        plt.savefig("Plots.png")
        plt.show()


        


if __name__ == "__main__":
    
    plotter = Plotter(cache_dir=".cache_dt5s_case1")
    plotter.plot_all()
    # plotter.plot_sensitivity()
    # plotter.plot_headways()

    # plotter.plot_fundamental_diagram()
    # plotter.animation(f".cache/{data_file_name}_fully_process_vehicles_{geo_hash}.csv")
    # print("Heatmap generated and saved successfully.")
    
    # plotter.plot(
    #     data_file_name=data_file_name,
    #     hash_params=params_hash,
    #     hash_geo=geo_hash,
    #     traffic_model=traffic_model_name
    # )
# row
