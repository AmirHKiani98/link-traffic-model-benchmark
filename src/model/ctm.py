"""
Cell Transmission Model (CTM) for traffic flow simulation.
This module implements the Cell Transmission Model (CTM) for traffic flow simulation.
This model is a discrete-time model that simulates the flow of traffic through a series of cells.
It is designed to be used in conjunction with the TrafficModel class and provides methods for
updating cell status based on traffic density, outflows, and entry flow.
"""

import logging
import math
import numpy as np
from rich.logging import RichHandler
from src.model.traffic_model import TrafficModel
from src.common_utility.units import Units
from src.common_utility.signal import is_red, normalize_status
logging.basicConfig(
    level="DEBUG",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)]
)
logger = logging.getLogger("rich")

class CTM(TrafficModel):
    """
    Class representing the Cell Transmission Model (CTM) for traffic flow simulation.
    """
    RESULT_CACHE_VERSION = 4
    @staticmethod
    def compute_flow(kwargs):
        """
        Computes the inflow into a cell based on the previous cell's occupancy 
        and the current cell's occupancy. The inflow is limited by the maximum 
        number of vehicles that can be in the cell and the maximum number of 
        vehicles that can flow into the cell.
        cell_capacity: Maximum number of vehicles that can be in the cell = N_i
        flow_capacity: Maximum number of vehicles that can flow into the cell = Q_i
        returns:
            inflow: The number of vehicles that can flow into the cell. Type: Units.Quantity
        """
        required_keys = {
            "prev_cell_occupancy", "current_cell_occupancy",
            "cell_capacity", "flow_capacity",
            "alpha", "dt"
        }
        if not required_keys.issubset(kwargs):
            missing = required_keys - kwargs.keys()
            raise ValueError(f"Missing required parameters for CTM.compute_flow(): {missing}")
        prev_cell_occupancy = kwargs["prev_cell_occupancy"]
        current_cell_occupancy = kwargs["current_cell_occupancy"]
        flow_capacity = kwargs["flow_capacity"]
        cell_capacity = kwargs["cell_capacity"]
        alpha = kwargs["alpha"]
        dt = kwargs["dt"]
        if not isinstance(dt, Units.Quantity):
            raise TypeError("dt must be a Units.Quantity")
        
        if isinstance(cell_capacity, Units.Quantity):
            cell_capacity = round(cell_capacity.to(1).value)
        if isinstance(flow_capacity, Units.Quantity):
            flow_capacity = round(flow_capacity.to(1).value)

        if isinstance(alpha, Units.Quantity):
            alpha = round(alpha.to(1).value)
        
        flow = min(
            prev_cell_occupancy,
            flow_capacity,
            alpha*(cell_capacity - current_cell_occupancy)
        ) / dt
        if flow < 0:
            flow = 0 * Units.PER_HR  # Ensure flow is non-negative
        return flow

    @staticmethod
    def predict(kwargs):
        """
        Predict the traffic flow using the Cell Transmission Model (CTM).

        Args:
            **kwargs: Keyword arguments containing the necessary parameters for prediction.

        Returns:
            tuple: Updated densities and outflows after applying the CTM model.
        """
        required_keys = {
            "cell_occupancies", "cell_capacities", "cell_lengths", "inflow",
            "free_flow_speed", "wave_speed", "q_max", "dt", "is_tl", "tl_status",
        }
        missing = required_keys - kwargs.keys()
        if missing:
            raise ValueError(f"Missing required parameters for CTM.predict(): {missing}")

        occupancy = np.asarray(kwargs["cell_occupancies"], dtype=float).copy()
        capacity = np.asarray(kwargs["cell_capacities"], dtype=float)
        lengths = np.asarray(kwargs["cell_lengths"], dtype=float)
        if not len(occupancy) or not (len(occupancy) == len(capacity) == len(lengths)):
            raise ValueError("CTM cell occupancy, capacity, and length arrays must have equal nonzero length")
        if np.any(lengths <= 0) or np.any(capacity < 0) or np.any(occupancy < 0):
            raise ValueError("CTM lengths must be positive and counts nonnegative")

        dt_seconds = kwargs["dt"].to(Units.S).value
        v = kwargs["free_flow_speed"].to(Units.M_PER_SEC).value
        w = kwargs["wave_speed"].to(Units.M_PER_SEC).value
        q_max = kwargs["q_max"].to(Units.PER_SEC).value
        if min(dt_seconds, v, w, q_max) <= 0:
            raise ValueError("CTM time step, speeds, and capacity must be positive")
        # Use actual cell lengths, including the shortened last cell. Both
        # characteristic speeds must travel no farther than ``courant_limit``
        # cells per substep (CFL condition). ``substeps`` overrides the count,
        # for numerical sensitivity checks only.
        courant_limit = float(kwargs.get("courant_limit") or 1.0)
        if not 0 < courant_limit <= 1:
            raise ValueError("CTM courant_limit must be in (0, 1]")
        substeps = kwargs.get("substeps")
        if substeps is None:
            substeps = math.ceil(dt_seconds * max(v, w) / (lengths.min() * courant_limit))
        substeps = int(substeps)
        if substeps < 1:
            raise ValueError("CTM substeps must be a positive integer")
        step_seconds = dt_seconds / substeps
        first_inflow = next(
            (value for cell_id, value in kwargs["inflow"].items() if float(cell_id) == 1.0),
            0 * Units.PER_SEC,
        )
        first_inflow_rate = first_inflow.to(Units.PER_SEC).value
        if first_inflow_rate < 0:
            raise ValueError("CTM boundary inflow must be nonnegative")
        red = kwargs["is_tl"] and is_red(kwargs["tl_status"])
        outflow_counts = np.zeros(len(occupancy), dtype=float)

        for _ in range(substeps):
            # Godunov demand and supply rates for unequal cell lengths.
            demand = np.minimum(q_max, v * occupancy / lengths)
            supply = np.minimum(q_max, w * np.maximum(capacity - occupancy, 0) / lengths)
            rates = np.zeros(len(occupancy), dtype=float)
            rates[:-1] = np.minimum(demand[:-1], supply[1:])
            rates[-1] = 0 if red else demand[-1]
            entering = min(first_inflow_rate, supply[0])
            new_occupancy = occupancy.copy()
            new_occupancy[0] += (entering - rates[0]) * step_seconds
            new_occupancy[1:] += (rates[:-1] - rates[1:]) * step_seconds
            occupancy = np.maximum(new_occupancy, 0)
            outflow_counts += rates * step_seconds

        outflow_veh_h = outflow_counts / dt_seconds * 3600
        return occupancy.tolist(), outflow_veh_h.tolist(), substeps

    @staticmethod
    def run(args):
        """
        Run the traffic model with the provided arguments.

        Args:
            args (list): A list of arguments containing the necessary parameters 
                 for running the model.
        Returns:
            None
        """
        occupancy_list = args["occupancy_list"]
        inflow = args["inflow"]
        is_tl = args["is_tl"]
        tl_status = normalize_status(args["tl_status"])
        trajectory_time = args["trajectory_time"]
        next_occupancy = args["next_occupancy"]
        link_id = args["link_id"]
        cell_capacities = args["cell_capacities"]
        flow_capacity = args["flow_capacity"]
        q_max = args["q_max"]
        alpha = args["alpha"]
        dt = args["dt"]
        actual_outflow = args["actual_outflow"]
        if not isinstance(occupancy_list, list) and not isinstance(occupancy_list, np.ndarray):
            raise TypeError("occupancy_list must be a list or numpy array.")

        if not isinstance(is_tl, bool):
            raise TypeError("is_tl must be a boolean")
        # Keep 0/1/None in the result so unknown states can be excluded from
        # signal-conditioned evaluation.
        if tl_status not in (0, 1, None):
            raise ValueError("tl_status must be 0 (red), 1 (green), or None")
        
        # Debug information
        # print(f"DEBUG: Running CTM for link_id: {link_id}, trajectory_time: {trajectory_time}")
        # print(f"DEBUG: occupancy_list length: {len(occupancy_list)}")
        # print(f"DEBUG: cell_capacities length: {len(cell_capacities)}")
        # print(f"DEBUG: occupancy_list: {occupancy_list}")
        # print(f"DEBUG: cell_capacities: {cell_capacities}")
        
        new_occupancy, new_outflow, substeps = CTM.predict({
            "cell_occupancies": occupancy_list,
            "inflow": inflow,
            "is_tl": is_tl,
            "tl_status": tl_status,
            "cell_capacities": cell_capacities,
            "cell_lengths": args["cell_lengths"],
            "free_flow_speed": args["free_flow_speed"],
            "wave_speed": args["wave_speed"],
            "flow_capacity": flow_capacity,
            "q_max": q_max,
            "alpha": alpha,
            "dt": dt,
            "courant_limit": args.get("courant_limit"),
            "substeps": args.get("substeps"),
        })
        


        return {
            "occupancy_list": occupancy_list,
            "inflow": {cell_id: inflow.to(Units.PER_HR).value for cell_id, inflow in inflow.items()},
            "actual_outflow": {cell_id: outflow.to(Units.PER_HR).value for cell_id, outflow in actual_outflow.items()},
            "link_id": link_id,
            "is_tl": is_tl,
            "tl_status": tl_status,
            "new_occupancy": new_occupancy,
            "new_outflow": new_outflow,
            "internal_substeps": substeps,
            "dt_seconds": dt.to(Units.S).value,
            "cell_lengths_m": list(args["cell_lengths"]),
            "free_flow_speed_km_h": args["free_flow_speed"].to(Units.KM_PER_HR).value,
            "wave_speed_km_h": args["wave_speed"].to(Units.KM_PER_HR).value,
            "trajectory_time": trajectory_time,
            "next_occupancy": next_occupancy
        }
