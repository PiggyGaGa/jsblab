"""Naturally aspirated fixed-pitch XML profile; delegates all physics to the backend."""

import math
from dataclasses import dataclass, field

from jsbsim_torch import FlightState, SimulationConfig
from jsbsim_torch.math.rotation import from_euler
from jsbsim_torch.models import LevelTrimConfig, build_piston_aircraft_simulation

from jsblab.viewer.viewer_config import FlightTelemetryChannelCfg

from .entity import AircraftEntityCfg


@dataclass(kw_only=True)
class PistonAircraftCfg(AircraftEntityCfg):
    initial_rpm: float = 0.0
    locked_surfaces: dict[str, float] = field(default_factory=dict)
    trim: LevelTrimConfig | None = None

    def get_telemetry_channels(self, runtime):
        """Piston-profile state semantics, independent of aircraft/task identity."""
        tanks = runtime.model.tanks.num_tanks
        return (
            *super().get_telemetry_channels(runtime),
            FlightTelemetryChannelCfg(
                name="Absolute rotor speed",
                field="shaft",
                unit="rpm",
                group="Propulsion",
                scale=30 / math.pi,
            ),
            FlightTelemetryChannelCfg(
                name="Tank contents",
                field=runtime.model.fuel_name,
                unit="kg",
                group="Energy",
                indices=tuple(range(tanks)),
            ),
            FlightTelemetryChannelCfg(
                name="Held tank fuel flow",
                field=runtime.model.fuel_name,
                unit="kg/s",
                group="Energy",
                indices=tuple(range(tanks, 2 * tanks)),
            ),
        )

    def get_telemetry_bounds(self, runtime, env_idx):
        # Use the public bank's actual row capacities; do not infer from fill level.
        return {
            ("Energy", f"Tank contents [{index + 1}]"): (0.0, capacity)
            for index, capacity in enumerate(
                runtime.model.tanks.capacity[env_idx].detach().cpu().tolist()
            )
        }

    def build(self, num_envs, device, dtype, sim_cfg, decimation, seed):
        source = self.get_aircraft_asset().load_dynamics()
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
            trim=self.trim,
            trim_controls=self.controls if self.trim is not None else None,
            config=SimulationConfig(dt=sim_cfg.dt, decimation=decimation),
            seed=seed,
        )
