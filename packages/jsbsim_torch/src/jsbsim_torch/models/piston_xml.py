"""Import naturally aspirated piston engine parameters and airframe feed lists."""

import math
from dataclasses import dataclass, replace
from xml.etree.ElementTree import Element

from ..dynamics.piston import PistonParameters
from ..math.units import FT_TO_M, HP_TO_W, LB_TO_KG, convert
from ._jsbsim_values import _number, _value
from .aircraft_xml import AircraftXml
from .expressions import UnsupportedModelError


@dataclass(frozen=True)
class PistonEngineDefinition:
    parameters: PistonParameters
    rated_power_w: float
    feeds: tuple[int, ...]


def _rated_fuel_consumption(p: PistonParameters, rated_power_w: float) -> float:
    """JSBSim's default ISFC calibration at the rated operating condition."""
    if p.strokes_per_cycle <= 0:
        raise ValueError("Piston engine strokes per cycle must be positive.")
    standard_pa = convert(29.92, "INHG", "PA")
    rated_piston_speed = p.rated_speed_rad_s * p.stroke_m / math.pi
    friction = p.static_fmep_pa + p.dynamic_fmep_pa_per_m_s * rated_piston_speed
    pumping = (standard_pa - p.max_manifold_pa) * p.volumetric_efficiency
    loss_power = (
        (pumping + friction)
        * p.displacement_m3
        * p.rated_speed_rad_s
        / (math.pi * p.strokes_per_cycle)
    )
    rated_indicated = rated_power_w + loss_power - p.static_friction_w
    rated_fuel_lb_h = (
        1.1
        * convert(p.displacement_m3, "M3", "IN3")
        * convert(p.rated_speed_rad_s, "RAD/SEC", "RPM")
        * p.volumetric_efficiency
        * (p.max_manifold_pa / standard_pa)
        / 9411
    )
    if rated_indicated <= 0 or rated_fuel_lb_h <= 0:
        raise ValueError(
            "Piston engine rating cannot yield a positive specific fuel consumption."
        )
    return rated_fuel_lb_h * LB_TO_KG / (3600 * rated_indicated)


def _read_engine(root: Element, feeds: tuple[int, ...]) -> PistonEngineDefinition:
    supported = {
        "minmp",
        "maxmp",
        "displacement",
        "maxhp",
        "bsfc",
        "cycles",
        "idlerpm",
        "maxrpm",
        "maxthrottle",
        "minthrottle",
        "sparkfaildrop",
        "volumetric-efficiency",
        "compression-ratio",
        "stroke",
        "peak-piston-speed",
        "static-friction",
        "static-fmep",
        "dynamic-fmep",
        "ram-air-factor",
        "air-intake-impedance-factor",
    }
    for child in root:
        if child.tag not in supported:
            raise UnsupportedModelError(
                f"Unsupported piston engine field <{child.tag}>."
            )

    rated = _value(root, "maxhp", "HP", "W", default=200 * HP_TO_W)
    consumption = _value(root, "bsfc", "LBS/HP*HR", "KG/J", default=-1.0)
    if rated <= 0:
        raise ValueError("Piston engine rated power must be positive.")
    if consumption == 0:
        raise ValueError("Piston engine specific fuel consumption cannot be zero.")

    intake = _value(root, "air-intake-impedance-factor", "1", "1", default=-1.0)
    min_throttle = _value(root, "minthrottle", "1", "1", default=0.0)
    max_throttle = _value(root, "maxthrottle", "1", "1", default=1.0)
    if not 0 <= min_throttle <= max_throttle <= 1:
        raise ValueError("Piston engine throttle bounds must be within [0,1].")
    spark_drop = _value(root, "sparkfaildrop", "1", "1", default=0.0)
    if not 0 <= spark_drop <= 1:
        raise ValueError("Piston engine spark failure drop must be within [0,1].")

    parameters = PistonParameters(
        displacement_m3=_value(root, "displacement", "IN3", "M3"),
        indicated_sfc_kg_j=consumption,
        idle_speed_rad_s=_value(
            root, "idlerpm", "RPM", "RAD/SEC", default=600 * math.pi / 30
        ),
        rated_speed_rad_s=_value(
            root, "maxrpm", "RPM", "RAD/SEC", default=2800 * math.pi / 30
        ),
        min_manifold_pa=_value(
            root, "minmp", "INHG", "PA", default=convert(6.5, "INHG", "PA")
        ),
        max_manifold_pa=_value(
            root, "maxmp", "INHG", "PA", default=convert(28.5, "INHG", "PA")
        ),
        stroke_m=_value(root, "stroke", "IN", "M", default=4.375 * 0.0254),
        peak_piston_speed_m_s=_value(
            root, "peak-piston-speed", "FT/SEC", "M/S", default=100 * FT_TO_M
        ),
        strokes_per_cycle=_value(root, "cycles", "1", "1", default=4.0),
        volumetric_efficiency=_value(
            root, "volumetric-efficiency", "1", "1", default=0.85
        ),
        compression_ratio=_value(root, "compression-ratio", "1", "1", default=8.5),
        static_friction_w=_value(
            root, "static-friction", "HP", "W", default=1.5 * HP_TO_W
        ),
        static_fmep_pa=_value(root, "static-fmep", "PA", "PA", default=46_500.0),
        dynamic_fmep_pa_per_m_s=_value(
            root, "dynamic-fmep", "PA", "PA", default=18_400.0
        ),
        ram_air_factor=_value(root, "ram-air-factor", "1", "1", default=1.0),
        airbox_impedance=None if intake < 0 else intake,
    )
    if consumption < 0:
        parameters = replace(
            parameters, indicated_sfc_kg_j=_rated_fuel_consumption(parameters, rated)
        )
    return PistonEngineDefinition(parameters, rated, feeds)


def read_piston_engines(model: AircraftXml) -> tuple[PistonEngineDefinition, ...]:
    """Read an external piston definition and feed indices for each engine in order."""
    root = model.aircraft.root
    tank_count = len(root.findall("propulsion/tank"))
    definitions = []
    for engine in root.findall("propulsion/engine"):
        document = model.references.get(engine)
        if document is None or document.root.tag != "piston_engine":
            raise UnsupportedModelError(
                "Each engine must reference an external <piston_engine>."
            )
        for child in engine:
            if child.tag not in {"feed", "thruster"}:
                raise UnsupportedModelError(
                    f"Unsupported piston engine mount field <{child.tag}>."
                )
        indices = tuple(_number(feed) for feed in engine.findall("feed"))
        if not indices or any(
            not index.is_integer() or not 0 <= index < tank_count for index in indices
        ):
            raise ValueError(
                "Each piston engine needs valid zero-based <feed> tank indices."
            )
        if len(set(indices)) != len(indices):
            raise ValueError("Piston engine <feed> tank indices must be unique.")
        definitions.append(
            _read_engine(document.root, tuple(int(index) for index in indices))
        )
    return tuple(definitions)
