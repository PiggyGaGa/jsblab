# Copyright 2026, The jsblab Contributors
# SPDX-License-Identifier: Apache-2.0
"""Task-independent native readback (VIS-005/006, TST-376/377).

Only public state, environmental/mass readers, action terms and aircraft-owned
channel metadata are used. No command/reward/observation/recorder evaluation.
"""

import math
from dataclasses import dataclass, field, replace

import torch
from jsbsim_torch.math.rotation import rotate, to_euler


def number(value):
    """JSON/GUI-safe scalar; unavailable/nonfinite readings stay unavailable."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().item()
    value = float(value)
    return value if math.isfinite(value) else None


def vector(value):
    return tuple(number(v) for v in value.detach().cpu().reshape(-1).tolist())


def display_bounds(bounds):
    """A declared finite, nondegenerate range; missing bounds are not invented."""
    if bounds is None or len(bounds) != 2:
        return None
    lo, hi = bounds
    if (
        lo is None
        or hi is None
        or not all(math.isfinite(v) for v in (lo, hi))
        or lo >= hi
    ):
        return None
    return float(lo), float(hi)


@dataclass(frozen=True)
class Reading:
    value: object = None
    unit: str = ""
    bounds: tuple[float, float] | None = None


@dataclass
class FlightTelemetry:
    key: tuple
    groups: dict[str, dict[str, Reading]]
    actions: list[dict] = field(default_factory=list)
    history: dict[str, float] = field(default_factory=dict)


def telemetry_key(env, env_idx):
    return env_idx, int(env.runtime.episodes[env_idx]), env.common_step_counter


def _channels(env, state, groups, env_idx):
    for entity in env.scene.entities.values():
        for channel in entity.cfg.get_telemetry_channels(env.runtime):
            if channel.group not in ("Actuators", "Propulsion", "Energy", "Dynamics"):
                raise ValueError(f"Unsupported telemetry group: {channel.group}")
            if not math.isfinite(channel.scale) or not math.isfinite(channel.offset):
                raise ValueError("Telemetry scale/offset must be finite")
            try:
                values = env.runtime.model.layout.view(state.systems, channel.field)[0]
            except KeyError:
                groups[channel.group][channel.name] = Reading(
                    None, channel.unit, display_bounds(channel.bounds)
                )
                continue
            indices = (
                range(values.numel()) if channel.indices is None else channel.indices
            )
            if not indices:
                groups[channel.group][channel.name] = Reading(None, channel.unit)
            for ordinal, index in enumerate(indices):
                label = f"{channel.name} [{ordinal + 1}]"
                if label in groups[channel.group]:
                    raise ValueError(f"Duplicate telemetry label: {label}")
                value = None
                if type(index) is int and 0 <= index < values.numel():
                    value = number(values[index] * channel.scale + channel.offset)
                groups[channel.group][label] = Reading(
                    value, channel.unit, display_bounds(channel.bounds)
                )
        for (group, label), bounds in entity.cfg.get_telemetry_bounds(
            env.runtime, env_idx
        ).items():
            if group in groups and label in groups[group]:
                groups[group][label] = replace(
                    groups[group][label], bounds=display_bounds(bounds)
                )


@torch.no_grad()
def read_flight_telemetry(env, env_idx):
    """Owned host scalars for the selected row; backend reads remain pure.

    Existing environment/mass readers evaluate batches on their native device;
    only selected-row results are copied to the host. Never assume still air,
    infer terrain from a display grid, or infer actuator response from a command.
    """
    state = env.sim.read_state([env_idx])
    position = vector(state.position_ned[0])
    euler = vector(torch.rad2deg(to_euler(state.quaternion[0])))
    rates = vector(torch.rad2deg(state.omega_body[0]))
    velocity = rotate(state.quaternion[0], state.velocity_body[0])
    horizontal = number(torch.linalg.vector_norm(velocity[:2]))
    attitude_valid = (
        euler[1] is not None and abs(math.cos(math.radians(euler[1]))) > 1e-6
    )
    track = number(torch.rad2deg(torch.atan2(velocity[1], velocity[0])).remainder(360))
    if horizontal is None or horizontal < 1e-6:
        track = None
    entity_name, entity = next(iter(env.scene.entities.items()))
    groups = {
        "Identity": {
            "Aircraft": Reading(getattr(entity.cfg, "aircraft", entity_name)),
            "Model": Reading(env.sim.model_id),
            "Environment": Reading(env_idx),
            "Episode": Reading(int(env.runtime.episodes[env_idx])),
            "Episode simulation time": Reading(number(env.sim.time[env_idx]), "s"),
            "Policy": Reading(getattr(env, "playback_policy_label", "External policy")),
        },
        "Attitude": {
            "Roll": Reading(euler[0] if attitude_valid else None, "deg"),
            "Pitch": Reading(euler[1], "deg"),
            "Heading (nose)": Reading(
                euler[2] % 360 if attitude_valid and euler[2] is not None else None,
                "deg",
            ),
            "Body p / q / r": Reading(rates, "deg/s"),
        },
        "Position and velocity": {
            "North / East / Down": Reading(position, "m, local NED"),
            "Height above NED origin": Reading(
                -position[2] if position[2] is not None else None, "m"
            ),
            "Altitude MSL": Reading(None, "m"),
            "Height AGL (configured terrain)": Reading(None, "m"),
            "Ground speed (horizontal)": Reading(horizontal, "m/s"),
            "True airspeed": Reading(None, "m/s"),
            "Ground track": Reading(track, "deg"),
            "CG climb rate": Reading(None, "m/s, up positive"),
            "Body ground u / v / w": Reading(
                vector(state.velocity_body[0]), "m/s, FRD"
            ),
            "Ground N / E / D": Reading(vector(velocity), "m/s"),
        },
        "Environment": {
            "Wind N / E / D": Reading(None, "m/s"),
            "Angle of attack": Reading(None, "deg"),
            "Sideslip": Reading(None, "deg"),
            "Mach": Reading(),
            "Density": Reading(None, "kg/m³"),
            "Temperature": Reading(None, "K"),
            "Pressure": Reading(None, "Pa"),
            "Dynamic pressure": Reading(None, "Pa"),
            "Atmosphere valid": Reading(),
        },
        "Mass": {
            "Gross mass": Reading(None, "kg"),
            "CG (body datum)": Reading(None, "m, FRD"),
        },
        "Commands": {},
        "Actuators": {},
        "Propulsion": {
            "Thrust": Reading(None, "N"),
            "Shaft power": Reading(None, "W"),
        },
        "Energy": {},
        "Dynamics": {
            "Acceleration": Reading(None, "m/s²"),
            "Load factor": Reading(None, "g"),
            "Net force (body)": Reading(None, "N"),
            "Net moment (body)": Reading(None, "N·m"),
            "Contact state": Reading(),
        },
        "Health": {
            "Latched physics fault code": Reading(int(env.sim.fault_codes[env_idx])),
            "Last transition": Reading("None"),
        },
    }
    sample_reader = getattr(env.runtime, "sample_environment", None)
    if callable(sample_reader):
        sample = sample_reader()
        air, atmosphere = sample.air, sample.atmosphere
        valid = bool(atmosphere.valid[env_idx])
        groups["Environment"].update(
            {
                "Wind N / E / D": Reading(vector(sample.wind_ned[env_idx]), "m/s"),
                "Angle of attack": Reading(
                    number(torch.rad2deg(air.alpha[env_idx]))
                    if not bool(air.low_speed[env_idx])
                    else None,
                    "deg",
                ),
                "Sideslip": Reading(
                    number(torch.rad2deg(air.beta[env_idx]))
                    if not bool(air.low_speed[env_idx])
                    else None,
                    "deg",
                ),
                "Mach": Reading(number(sample.mach[env_idx]) if valid else None),
                "Density": Reading(
                    number(atmosphere.density[env_idx]) if valid else None, "kg/m³"
                ),
                "Temperature": Reading(
                    number(atmosphere.temperature[env_idx]) if valid else None, "K"
                ),
                "Pressure": Reading(
                    number(atmosphere.pressure[env_idx]) if valid else None, "Pa"
                ),
                "Dynamic pressure": Reading(
                    number(air.dynamic_pressure[env_idx]) if valid else None, "Pa"
                ),
                "Atmosphere valid": Reading(valid),
            }
        )
        groups["Position and velocity"].update(
            {
                "Altitude MSL": Reading(
                    number(
                        env.runtime.environment.origin[env_idx]
                        - state.position_ned[0, 2]
                    ),
                    "m",
                ),
                "Height AGL (configured terrain)": Reading(
                    number(sample.height_agl[env_idx]), "m"
                ),
                "True airspeed": Reading(number(air.speed[env_idx]), "m/s"),
                "CG climb rate": Reading(
                    number(-sample.cg_position_velocity_ned[env_idx, 2])
                    if sample.cg_position_velocity_ned is not None
                    else None,
                    "m/s, up positive",
                ),
            }
        )
    mass_reader = getattr(env.sim, "read_mass_sample", None)
    if callable(mass_reader):
        mass = mass_reader()
        if bool(mass.valid[env_idx]):
            groups["Mass"] = {
                "Gross mass": Reading(number(mass.mass[env_idx]), "kg"),
                "CG (body datum)": Reading(vector(mass.cg_body[env_idx]), "m, FRD"),
                "Mass rate": Reading(number(mass.mass_dot[env_idx]), "kg/s"),
            }
    for name, width in env.runtime.controls.specification:
        values = vector(env.runtime.controls.view(env.scene.controls, name)[env_idx])
        for index in range(width):
            groups["Commands"][f"{name} [{index + 1}]"] = Reading(
                values[index], "model input"
            )
    result = FlightTelemetry(telemetry_key(env, env_idx), groups)
    if int(env.episode_length_buf[env_idx]) > 0:
        for term_name in env.action_manager.active_terms:
            term = env.action_manager.get_term(term_name)
            raw = vector(term.raw_action[env_idx])
            processed = getattr(term, "processed_actions", None)
            clipped = getattr(term, "clipped_actions", None)
            declared = getattr(term, "command_bounds", None)
            outputs = (
                (None,) * len(raw) if processed is None else vector(processed[env_idx])
            )
            flags = (
                (None,) * len(raw)
                if clipped is None
                else clipped[env_idx].detach().cpu().tolist()
            )
            names = []
            for name in getattr(term.cfg, "control_names", ()):
                target = env.runtime.controls.state_slice(name)
                names.extend(
                    f"{name} [{i + 1}]" for i in range(target.stop - target.start)
                )
            for index, value in enumerate(raw):
                result.actions.append(
                    {
                        "name": names[index]
                        if index < len(names)
                        else f"{term_name} [{index + 1}]",
                        "input": value,
                        "command": outputs[index],
                        "bounds": None
                        if declared is None
                        else display_bounds(vector(declared[index])),
                        "clipped": flags[index]
                        if value is not None and outputs[index] is not None
                        else None,
                    }
                )
    reasons = env.extras.get("termination_terms", {})
    events = [name for name, values in reasons.items() if bool(values[env_idx])]
    groups["Health"]["Last transition"] = Reading(
        ", ".join(events)
        if events
        else ("None" if not env.common_step_counter else "Continuing")
    )
    _channels(env, state, groups, env_idx)
    for name, value in (
        ("North (m)", position[0]),
        ("East (m)", position[1]),
        ("Local up (m)", -position[2] if position[2] is not None else None),
        ("Ground speed (m/s)", horizontal),
    ):
        if value is not None:
            result.history[name] = value
    return result
