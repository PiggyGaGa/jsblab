import enum
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class FlightTelemetryChannelCfg:
    """Aircraft-owned physical meaning for a named subsystem state (VIS-005/006)."""

    name: str
    field: str
    unit: str
    group: Literal["Actuators", "Propulsion", "Energy", "Dynamics"]
    indices: tuple[int, ...] | None = None
    scale: float = 1.0
    offset: float = 0.0
    bounds: tuple[float, float] | None = None
    """Optional declared display range, in the converted unit; not a safety limit."""


@dataclass(kw_only=True)
class ViewerConfig:
    class OriginType(enum.Enum):
        """The frame in which the camera position and target are defined."""

        AUTO = enum.auto()
        """Track the first non-fixed body, or fall back to a free camera."""
        WORLD = enum.auto()
        """Free camera at the configured lookat point."""
        ASSET_ROOT = enum.auto()
        """Track the root body of the asset defined by entity_name."""
        ASSET_BODY = enum.auto()
        """Track the body defined by body_name in the asset defined by
    entity_name."""

    # Options that apply to every origin type.
    origin_type: OriginType = OriginType.AUTO

    height: int = 240
    width: int = 320

    enable_reflections: bool = True
    enable_shadows: bool = True

    geom_group: tuple[int, int, int, int, int, int] = (1, 1, 1, 0, 0, 0)
    """Which geom visualization groups the offscreen renderer draws."""

    site_group: tuple[int, int, int, int, int, int] = (1, 1, 1, 0, 0, 0)
    """Which site visualization groups the offscreen renderer draws."""

    env_idx: int = 0
    """Environment rendered as the primary env and tracked by the camera."""

    max_extra_envs: int = 2
    """Number of neighboring environments to render around env_idx."""

    reward_bar_max_terms: int = 20
    """Maximum number of reward terms shown in the Viser reward bar panel.

  Terms beyond this limit are dropped (with a warning). Raise it for
  environments with many reward terms."""

    # Camera placement.
    distance: float = 5.0
    elevation: float = -45.0
    azimuth: float = 90.0

    fovy: float | None = None
    """Vertical field of view in degrees. None keeps the model default."""

    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Look-at target in the world frame. Only used by the AUTO and WORLD free
  cameras; the ASSET_ROOT and ASSET_BODY tracking cameras ignore it."""

    # Fields specific to the ASSET_ROOT and ASSET_BODY tracking cameras.
    entity_name: str | None = None
    """Entity tracked by the camera. Auto-detected if the scene has exactly one
  entity."""

    body_name: str | None = None
    """Body tracked by the camera. Required for ASSET_BODY."""

    # Flight-only rendering options (VIS-001–004). Distances are in metres.
    aircraft_scale: float = 1.0
    """Display scale applied to the aircraft visual mesh or generic glyph."""
    trail_max_points: int = 2000
    """Bounded history for the selected environment's current episode."""
    flight_history_length: int = 300
    """Rolling live samples for the selected environment across episodes."""
    signal_names: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    """Optional ordered (English label, unit) pairs by observation or target path."""
    signal_comparisons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Chart title to target, feedback and optional error paths (group/name)."""
    flight_scene_mode: Literal["Attitude", "Trajectory"] = "Attitude"
    attitude_distance: float = 20.0
    """Attitude-only camera distance, independent of world trajectory extent."""
    attitude_spacing: float = 16.0
    """Display-only slot spacing in metres before aircraft_scale. Allow for wingspan."""
    trajectory_plot_hz: float = 2.0
    """Maximum Plotly spatial-plot updates per wall-clock second; physics unchanged."""
