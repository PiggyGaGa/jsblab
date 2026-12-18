"""Generic flight entity bindings (SCP-014/022/023, ENV-001/002, TST-360)."""

from dataclasses import dataclass, field
from pathlib import Path

import torch

from jsblab.asset_zoo import AircraftAsset, VisualMesh, load_aircraft_asset
from jsblab.utils.lab_api.string import resolve_matching_names
from jsblab.viewer.viewer_config import FlightTelemetryChannelCfg


@dataclass
class EntityCfg:
    position_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_body: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    controls: dict[str, float] = field(default_factory=dict)
    telemetry_channels: tuple[FlightTelemetryChannelCfg, ...] = ()

    def get_telemetry_channels(self, runtime):
        """Presentation metadata; never evaluates physics or task terms."""
        return self.telemetry_channels

    def get_telemetry_bounds(self, runtime, env_idx):
        """Optional row-dependent display ranges keyed by (group, reading label)."""
        return {}

    def get_visual_model(self) -> VisualMesh | None:
        """Optional mesh resource used by the flight viewer."""
        return

    def build(self, num_envs, device, dtype, sim_cfg, decimation, seed):
        raise NotImplementedError(
            "Supply a flight model factory configuration or an explicit native runtime."
        )


@dataclass(kw_only=True)
class AircraftEntityCfg(EntityCfg):
    """XML-backed resources shared by aircraft physics profiles and renderers."""

    aircraft: str
    asset_root: str | Path | None = None

    def get_aircraft_asset(self) -> AircraftAsset:
        return load_aircraft_asset(self.aircraft, asset_root=self.asset_root)

    def get_visual_model(self) -> VisualMesh | None:
        return self.get_aircraft_asset().visual


class Entity:
    def __init__(self, cfg, runtime):
        self.cfg = cfg
        self.runtime = runtime
        self.actuator_names = tuple(
            name for name, width in runtime.controls.specification if width
        )
        self.num_actuators = len(self.actuator_names)
        self.body_names = ("aircraft",)
        self.num_bodies = 1
        self.num_geoms = self.num_sites = 0
        self.num_cameras = self.num_lights = self.num_materials = self.num_textures = (
            self.num_pairs
        ) = 0
        self.geom_names = self.site_names = ()
        self.camera_names = self.light_names = self.material_names = (
            self.texture_names
        ) = self.pair_names = ()
        prototype = runtime.simulation.read_state().data
        self.controls = prototype.new_zeros((prototype.shape[0], runtime.controls.size))
        trim = getattr(runtime, "trim_result", None)
        if trim is None:
            self.default_controls = torch.zeros_like(self.controls)
            for name, value in cfg.controls.items():
                self.default_controls[:, runtime.controls.state_slice(name)] = value
        else:
            self.default_controls = trim.controls.clone()
        self.controls.copy_(self.default_controls)

    @property
    def data(self):
        return self.runtime.simulation.read_state()

    def find_actuators(self, names, preserve_order=False):
        return resolve_matching_names(
            names, self.actuator_names, preserve_order=preserve_order
        )

    def find_bodies(self, names, preserve_order=False):
        return resolve_matching_names(
            names, self.body_names, preserve_order=preserve_order
        )

    def reset(self, env_ids):
        self.controls[env_ids] = self.default_controls[env_ids]
