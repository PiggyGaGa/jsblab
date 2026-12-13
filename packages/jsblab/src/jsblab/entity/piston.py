"""Naturally aspirated fixed-pitch XML profile; delegates all physics to the backend."""

import math
from dataclasses import dataclass, field

from jsbsim_torch import FlightState, SimulationConfig
from jsbsim_torch.math.rotation import from_euler
from jsbsim_torch.models import build_piston_aircraft_simulation

from jsblab.asset_zoo import load_aircraft

from .entity import EntityCfg


@dataclass(kw_only=True)
class PistonAircraftCfg(EntityCfg):
    aircraft: str
    initial_rpm: float = 0.0
    locked_surfaces: dict[str, float] = field(default_factory=dict)

    def build(self, num_envs, device, dtype, sim_cfg, decimation, seed):
        source = load_aircraft(self.aircraft)
        state = FlightState.zeros(num_envs, device=device, dtype=dtype)
        state.position_ned[:] = state.data.new_tensor(self.position_ned)
        state.velocity_body[:] = state.data.new_tensor(self.velocity_body)
        state.quaternion[:] = from_euler(
            state.data.new_tensor(self.euler_rad).expand(num_envs, -1)
        )
        count = len(source.aircraft.root.findall("propulsion/engine"))
        speed = state.data.new_full((num_envs, count), self.initial_rpm * math.pi / 30)
        return build_piston_aircraft_simulation(
            source,
            state,
            initial_shaft_speed=speed,
            locked_surfaces=self.locked_surfaces,
            config=SimulationConfig(dt=sim_cfg.dt, decimation=decimation),
            seed=seed,
        )
