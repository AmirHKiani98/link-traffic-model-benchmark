"""
PW. Slightly different than what Maz wrote. 
"""

import math
from copy import deepcopy
from src.model.traffic_model import TrafficModel
from src.common_utility.units import Units
from src.common_utility.signal import is_red, normalize_status

class PW(TrafficModel):
    # 7: density update in CFL-compliant substeps by default.
    RESULT_CACHE_VERSION = 7

    @staticmethod
    def cfl_substeps(speeds_m_s, lengths_m, dt_s, courant_limit=1.0):
        """Fewest substeps for which no cell's speed crosses more than ``courant_limit`` cells."""
        courant = max((speed * dt_s / length for speed, length in zip(speeds_m_s, lengths_m)), default=0.0)
        return max(1, math.ceil(courant / courant_limit))

    @staticmethod
    def density_substeps(vehicles, speeds_m_s, lengths_m, inflow_veh_s, dt_s, red, substeps):
        """Upwind density update over ``substeps`` equal steps, speeds held at their values at t.

        Returns the cell vehicles at t + dt and the vehicles that left each
        cell during the interval. Each substep applies the same flux and limiter
        as the single-step update; when every Courant number is at most one the
        limiter never binds and the scheme is the standard explicit upwind one.
        """
        vehicles = [float(value) for value in vehicles]
        step = dt_s / substeps
        departed = [0.0] * len(vehicles)
        for _ in range(substeps):
            incoming = inflow_veh_s * step
            updated = []
            for i, (count, speed, length) in enumerate(zip(vehicles, speeds_m_s, lengths_m)):
                flux = 0.0 if (red and i == len(vehicles) - 1) else count / length * speed
                available = count + incoming
                outgoing = min(flux * step, available)
                updated.append(available - outgoing)
                departed[i] += outgoing
                incoming = outgoing
            vehicles = updated
        return vehicles, departed

    @staticmethod
    def run(args):
        """
        Run the PW model.
        """
        # Required arguments
        required_arguments = [
            "densities", # list[Units]
            "speeds", # list[Units]
            "cell_lengths", # list[Units]
            "dt", # Units
            "free_flow_speed", # Units
            "jam_density_link", # Units
            "tl_status",
            "next_occupancy", # list[unitless]
            "trajectory_time",
            "inflow",
            "actual_outflow", # dict[str, Units]

        ]
        for arg in required_arguments:
            if arg not in args:
                raise ValueError(f"Missing required argument: {arg}")
        densities = args["densities"]
        speeds = args["speeds"]
        
        num_cells = len(args["densities"])
        free_flow_speed = args["free_flow_speed"]
        jam_density_link = args["jam_density_link"]
        tl_status = normalize_status(args["tl_status"])

        epss = 0.1 * Units.PER_M # a small value
        new_densities = deepcopy(densities)
        new_speeds = deepcopy(speeds)
        next_occupancy = args["next_occupancy"]
        new_outflows = [0] * num_cells
        cell_lengths = args["cell_lengths"]

        dt = args["dt"]

        c = 8
        critical_density = 100 * Units.PER_KM
        tau = 1
        c0 = free_flow_speed/(tau**2)
        first_cell_inflow = next(
            (value for cell_id, value in args["inflow"].items() if float(cell_id) == 1.0),
            0 * Units.PER_HR,
        )
        # Compute every flux from the old state so adjacent cells exchange the
        # same vehicle count. A red light closes only the downstream boundary.
        old_fluxes = [density * speed for density, speed in zip(densities, speeds)]
        if is_red(tl_status):
            old_fluxes[-1] = 0 * Units.PER_HR
        for i in range(num_cells):
            incoming_flux = first_cell_inflow if i == 0 else new_outflows[i - 1]
            available = densities[i] * cell_lengths[i] + incoming_flux * dt
            # A five-second explicit flux can exceed all vehicles in a short
            # cell. Limiting the shared interface flux keeps the link mass
            # balance exact and prevents a negative first/interior cell.
            outgoing_count = min(old_fluxes[i] * dt, available)
            outgoing_flux = outgoing_count / dt
            new_densities[i] = (available - outgoing_count) / cell_lengths[i]

            if 0 <= densities[i] <= critical_density:
                eq_speed = free_flow_speed
            else:
                eq_speed = c * (jam_density_link / densities[i] - 1) * Units.KM_PER_HR
            term = (dt.to(Units.HR).value * (eq_speed - speeds[i]) / tau).to(Units.KM_PER_HR)
            if i == 0:
                new_speed = speeds[i] + term
            else:
                new_speed = speeds[i] - (dt / cell_lengths[i]) * speeds[i] * (speeds[i] - speeds[i - 1]) + term
            if i < num_cells - 1:
                new_speed -= (dt / cell_lengths[i]) * c0**2 * (densities[i + 1] - densities[i]) / (densities[i] + epss)
            if i == num_cells - 1 and is_red(tl_status):
                new_speed = 0 * Units.KM_PER_HR
            new_speeds[i] = max(new_speed, 0 * Units.KM_PER_HR)
            new_outflows[i] = outgoing_flux

        # The density update runs in substeps that satisfy the CFL condition
        # (no cell's speed crosses more than ``courant_limit`` cells per
        # substep), with speeds held at their values at t, as in the flux
        # above. ``substeps=1`` runs a single explicit step, which
        # violates the condition, for sensitivity checks only.
        substeps = args.get("substeps")
        if substeps is None:
            substeps = "cfl"
        if substeps != 1:
            lengths_m = [length.to(Units.M).value for length in cell_lengths]
            speeds_m_s = [max(0.0, (speed if isinstance(speed, Units.Quantity) else speed * Units.KM_PER_HR)
                              .to(Units.M_PER_SEC).value) for speed in speeds]
            dt_s = dt.to(Units.S).value
            if substeps == "cfl":
                substeps = PW.cfl_substeps(speeds_m_s, lengths_m, dt_s, float(args.get("courant_limit") or 1.0))
            vehicles = [(density * length).to(1).value for density, length in zip(densities, cell_lengths)]
            vehicles, departed = PW.density_substeps(
                vehicles, speeds_m_s, lengths_m, first_cell_inflow.to(Units.PER_SEC).value, dt_s,
                is_red(tl_status), int(substeps))
            new_densities = [count / length * Units.PER_M for count, length in zip(vehicles, lengths_m)]
            new_outflows = [count / dt for count in departed]

        density_value = []
        speed_value = []
        
        if len(new_densities) != len(cell_lengths):
            raise ValueError("Length of items:", len(new_densities), len(new_speeds), len(cell_lengths), num_cells)
        if len(new_densities) != len(next_occupancy):
            raise ValueError("Length of items:", len(new_densities), len(new_speeds), len(cell_lengths), num_cells)
        if len(new_densities) != len(new_speeds):
            raise ValueError("Length of items:", len(new_densities), len(new_speeds), len(cell_lengths), num_cells)
        next_density_value = []
        for i in range(num_cells):
            density = new_densities[i]
            speed = new_speeds[i]
            if not isinstance(density, Units.Quantity):
                raise ValueError(f"Density {density} is not of type Units")
            
            if not isinstance(speed, Units.Quantity):
                speed = speed * Units.KM_PER_HR

            density = density.to(Units.PER_M).value
            new_density = (next_occupancy[i] / cell_lengths[i]).to(Units.PER_M).value
            next_density_value.append(new_density)
            speed = speed.to(Units.KM_PER_HR).value
            density_value.append(density)
            speed_value.append(speed)
        trajectory_time = args["trajectory_time"]
        actual_inflow = args["inflow"]
        actual_outflow = args["actual_outflow"]
        return {
            "new_densities": density_value,
            "new_speeds": speed_value,
            "next_densities": next_density_value,
            "cell_lengths": [length.to(Units.M).value for length in cell_lengths],
            "link_id": args["link_id"],
            "tl_status": tl_status,
            "trajectory_time": float(trajectory_time) if isinstance(trajectory_time, Units.Quantity) else trajectory_time,
            "outflow": [(outflow).to(Units.PER_HR).value if isinstance(outflow, Units.Quantity) else outflow for outflow in new_outflows],
            "inflow": {cell_id: inflow.to(Units.PER_HR).value for cell_id, inflow in actual_inflow.items()},
            "next_inflow": [],
            "actual_outflow": {cell_id: value.to(Units.PER_HR).value for cell_id, value in actual_outflow.items()}
        }
