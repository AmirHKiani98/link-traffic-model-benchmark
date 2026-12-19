"""
Implementation of the LTM traffic model
This code has be inspired by Maziar Zamanpour original code in colab:
https://colab.research.google.com/drive/1GCNJirX8MgCMaBJ03yjMXGz26yfK_RwI#scrollTo=FzfLO1MM4iLr
"""
import logging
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

class LTM(TrafficModel):
    """
    Class representing a LTM traffic model.
    """
    RESULT_CACHE_VERSION = 3
    @staticmethod
    def run(args):
        """
        Run the LTM model with the given arguments.
        """
        if args.get("task_type") == "link":
            return LTM.run_link(args)
        # Required arguments
        required_args = [
            "link_id",
            "cell_id",
            "x",
            "dt",
            "trajectory_time",
            "N_t_x_over_uf_0",
            "N_t_linklength_minus_x_over_wave_L",
            "N_teps_x_over_uf_0",
            "N_tpes_linklength_minus_x_over_wave_L",
            "N_t_xeps_over_uf_0",
            "N_t_linklength_minus_xeps_over_wave_L",
            "next_occupancy",
            "jam_density_link",
            "link_length",
            "eps_x",
            "eps_t",
            "next_exit",
            "actual_outflow"
        ]
        for arg in required_args:
            if arg not in args:
                raise ValueError(f"Missing required argument: {arg}")
        N_t_x_over_uf_0 = args["N_t_x_over_uf_0"]
        N_t_linklength_minus_x_over_wave_L = args["N_t_linklength_minus_x_over_wave_L"]
        N_teps_x_over_uf_0 = args["N_teps_x_over_uf_0"]
        N_tpes_linklength_minus_x_over_wave_L = args["N_tpes_linklength_minus_x_over_wave_L"]
        N_t_xeps_over_uf_0 = args["N_t_xeps_over_uf_0"]
        N_t_linklength_minus_xeps_over_wave_L = args["N_t_linklength_minus_xeps_over_wave_L"]
        next_occupancy = args["next_occupancy"]
        trajectory_time = args["trajectory_time"]
        cell_length = args["cell_length"]
        actual_outflow = args["actual_outflow"]
        x = args["x"]
        eps_t = args["eps_t"]
        eps_x = args["eps_x"]

        N_t_x = min(
            N_t_x_over_uf_0,
            N_t_linklength_minus_x_over_wave_L
        )

        N_teps_x = min(
            N_teps_x_over_uf_0,
            N_tpes_linklength_minus_x_over_wave_L
        )

        N_t_xeps = min(
            N_t_xeps_over_uf_0,
            N_t_linklength_minus_xeps_over_wave_L
        )
        cell_id = args["cell_id"]
        link_id = args["link_id"]
        q = ((N_teps_x - N_t_x)/(eps_t)).to(Units.PER_HR)
        k = -1 * ((N_t_xeps - N_t_x)/(eps_x)).to(Units.PER_KM)
        return {
            "q": q.value,
            "k": k.value,
            "next_occupancy": next_occupancy,
            "next_k": (next_occupancy/cell_length).to(Units.PER_KM).value,
            "next_q": actual_outflow.to(Units.PER_HR).value,
            "link_id": link_id,
            "tl_status": args.get("tl_status"),
            "cell_id": cell_id,
            "x": x.to(Units.M).value,
            "trajectory_time": trajectory_time
        }

    @staticmethod
    def run_link(args):
        """One-step link transmission using cumulative boundary counts at t."""
        required = {"link_id", "trajectory_time", "dt", "link_length", "jam_density_link",
                    "q_max", "N_up_free", "N_down_wave", "N_up_current", "N_down_current",
                    "current_number_of_vehicles", "next_occupancy", "inflow",
                    "actual_outflow", "tl_status", "is_tl"}
        missing = required - args.keys()
        if missing:
            raise ValueError(f"Missing LTM link task fields: {sorted(missing)}")
        dt = args["dt"]
        q_cap = (args["q_max"] * dt).to(1).value
        jam_vehicles = (args["jam_density_link"] * args["link_length"]).to(1).value
        sending = max(0.0, min(q_cap, args["N_up_free"] - args["N_down_current"]))
        receiving = max(0.0, min(q_cap,
                                  args["N_down_wave"] + jam_vehicles - args["N_up_current"]))
        status = normalize_status(args["tl_status"])
        if args["is_tl"] and is_red(status):
            sending = 0.0
        inflow = args["inflow"]
        first_cell = min(inflow, key=lambda cell_id: float(cell_id)) if inflow else None
        boundary_inflow = (inflow[first_cell] * dt).to(1).value if first_cell is not None else 0.0
        admitted = min(max(0.0, boundary_inflow), receiving)
        current = float(args["current_number_of_vehicles"])
        outflow = min(sending, max(0.0, current + admitted))
        return {
            "link_id": args["link_id"],
            "trajectory_time": args["trajectory_time"],
            "tl_status": status,
            "current_number_of_vehicles": current,
            "next_occupancy": args["next_occupancy"],
            "new_occupancy": current + admitted - outflow,
            "new_inflow": (admitted / dt).to(Units.PER_HR).value,
            "new_outflow": (outflow / dt).to(Units.PER_HR).value,
            "sending_count": sending,
            "receiving_count": receiving,
            "link_length_m": args["link_length"].to(Units.M).value,
            "actual_outflow": {cell_id: value.to(Units.PER_HR).value
                               for cell_id, value in args["actual_outflow"].items()},
        }

