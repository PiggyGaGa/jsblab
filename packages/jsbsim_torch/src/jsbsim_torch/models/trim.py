"""Batched still-air level trim against the runtime's reset dynamics (TRM-001/002)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from ..dynamics.state import FlightState
from ..math._checks import parameter
from ..math.rotation import from_euler, to_euler

if TYPE_CHECKING:
    from .assembly import ConfiguredSimulation


@dataclass(frozen=True, kw_only=True)
class LevelTrimConfig:
    """Bounds in radians, normalized commands, and componentwise SI tolerances."""

    mode: Literal["longitudinal", "full"] = "full"
    alpha_bounds: tuple[float, float] = (-0.15, 0.25)
    bank_limit: float = 0.35
    throttle: str = "throttle"
    pitch: str = "fcs/pitch-trim-cmd-norm"
    roll: str = "fcs/roll-trim-cmd-norm"
    yaw: str = "fcs/yaw-trim-cmd-norm"
    max_iterations: int = 30
    vertical_speed_tol: float = 1e-3
    acceleration_tol: float = 1e-3
    angular_acceleration_tol: float = 1e-4
    shaft_acceleration_tol: float = 1e-2

    def __post_init__(self):
        if self.mode not in ("longitudinal", "full"):
            raise ValueError("Unknown level trim mode")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("Trim requires a positive iteration limit")
        low, high = self.alpha_bounds
        if (
            not -math.pi / 2 < low < high < math.pi / 2
            or not 0 < self.bank_limit < math.pi / 2
        ):
            raise ValueError("Invalid trim angle bounds")
        tolerances = (
            self.vertical_speed_tol,
            self.acceleration_tol,
            self.angular_acceleration_tol,
            self.shaft_acceleration_tol,
        )
        if not all(math.isfinite(value) and value > 0 for value in tolerances):
            raise ValueError("Trim tolerances must be finite and positive")


@dataclass
class TrimResult:
    """Owned candidates. Check convergence before using a row for initialization."""

    state: FlightState
    controls: Tensor
    converged: Tensor
    iterations: Tensor
    residual_names: tuple[str, ...]
    residuals: Tensor
    config: LevelTrimConfig

    def summary(self, runtime: ConfiguredSimulation) -> dict:
        """Report batch errors and one complete, named SI operating point."""

        def fields(layout, data):
            return {
                name: layout.view(data, name)[0].tolist()
                for name, width in layout.specification
                if width
            }

        self.require_convergence()
        velocity = self.state.velocity_body[0]
        return {
            "model_id": runtime.simulation.model_id,
            "config": asdict(self.config),
            "rows": self.converged.numel(),
            "max_iterations_used": int(self.iterations.max()),
            "max_abs_residuals": dict(
                zip(
                    self.residual_names,
                    self.residuals.abs().amax(0).tolist(),
                    strict=True,
                )
            ),
            "row_0": {
                "true_airspeed_m_s": float(torch.linalg.vector_norm(velocity)),
                "alpha_rad": float(torch.atan2(velocity[2], velocity[0])),
                "position_ned_m": self.state.position_ned[0].tolist(),
                "velocity_body_m_s": velocity.tolist(),
                "euler_rad": to_euler(self.state.quaternion[:1])[0].tolist(),
                "omega_body_rad_s": self.state.omega_body[0].tolist(),
                "systems": fields(runtime.model.layout, self.state.systems),
                "controls": fields(runtime.controls, self.controls),
            },
        }

    def require_convergence(self):
        failed = (~self.converged).nonzero().flatten()
        if failed.numel():
            row = int(failed[0])
            residuals = dict(
                zip(self.residual_names, self.residuals[row].tolist(), strict=True)
            )
            raise ValueError(
                f"Level trim failed for {failed.numel()} row(s). "
                f"Row {row} after {int(self.iterations[row])} iterations: {residuals}"
            )


def _bounded_solve(residual, initial, lower, upper, max_iterations):
    """Damped least squares in unit-box coordinates with per-row step acceptance."""
    span = upper - lower
    x = ((initial - lower) / span).clamp(0, 1)
    batch, width = x.shape
    iterations = torch.zeros(batch, device=x.device, dtype=torch.long)
    damping = x.new_full((batch, 1), 1e-3)
    delta = torch.finfo(x.dtype).eps ** (1 / 3)
    perturbations = torch.eye(width, device=x.device, dtype=x.dtype) * delta

    def evaluate(point):
        return residual(lower + span * point)

    error = evaluate(x)
    for _ in range(max_iterations):
        active = torch.isfinite(error).all(-1) & (error.abs().amax(-1) > 1)
        if not bool(active.any()):
            break
        iterations += active.long()
        columns = []
        # Each evaluation covers all independent flight conditions. One-sided
        # differences at the limits keep every trial within the model domain.
        for index, shift in enumerate(perturbations):
            plus = (x + shift).clamp_max(1)
            minus = (x - shift).clamp_min(0)
            distance = plus[:, index] - minus[:, index]
            columns.append((evaluate(plus) - evaluate(minus)) / distance[:, None])
        jacobian = torch.stack(columns, -1)
        valid = active & torch.isfinite(jacobian).all(dim=(1, 2))
        jacobian = torch.where(valid[:, None, None], jacobian, 0.0)
        rhs = torch.where(valid[:, None], -error, 0.0)
        # Augment the system to keep it full rank even at actuator saturation.
        scale = torch.linalg.vector_norm(jacobian, dim=1).clamp_min(1)
        regularizer = torch.diag_embed(damping.sqrt() * scale)
        matrix = torch.cat((jacobian, regularizer), dim=1)
        target = torch.cat((rhs, torch.zeros_like(x)), dim=1)
        step = torch.linalg.lstsq(
            matrix, target.unsqueeze(-1), driver="gels"
        ).solution.squeeze(-1)
        candidate = (x + step).clamp(0, 1)
        trial = evaluate(candidate)
        improved = valid & (trial.square().sum(-1) < error.square().sum(-1))
        x = torch.where(improved[:, None], candidate, x)
        error = torch.where(improved[:, None], trial, error)
        damping = torch.where(improved[:, None], damping * 0.2, damping * 10).clamp(
            1e-8, 1e6
        )
    return lower + span * x, iterations


@torch.no_grad()
def solve_level_trim(
    runtime: ConfiguredSimulation,
    controls: Tensor,
    config: LevelTrimConfig | None = None,
    *,
    shaft_limits_rad_s: tuple[tuple[float, float], ...] = (),
) -> TrimResult:
    """Trim each constructor row at its altitude, speed magnitude and yaw.

    Assumes still air, zero sideslip, zero body rates and forward flight.
    All engines share one throttle. Each signed shaft speed has independent
    increasing bounds. Other controls and initial tank contents stay fixed.
    """
    if config is None:
        config = LevelTrimConfig()
    sim = runtime.simulation
    base = sim.read_initial_state()
    layout = runtime.controls
    controls = parameter(
        controls,
        shape=(sim.num_envs, layout.size),
        reference=base.data,
        label="Trim controls",
    )
    speed = torch.linalg.vector_norm(base.velocity_body, dim=-1)
    if not bool((torch.isfinite(speed) & (speed > 0)).all()):
        raise ValueError("Level trim requires positive finite airspeed")
    wind = runtime.environment.wind_at(base.position_ned, torch.zeros_like(speed))
    if runtime.wind_states or runtime.environment.gusts or bool((wind != 0).any()):
        raise ValueError("Level trim requires still air")
    full = config.mode == "full"
    names = [config.throttle, config.pitch]
    if full:
        names.extend((config.roll, config.yaw))
    if len(set(names)) != len(names):
        raise ValueError("Trim controls must be distinct")
    fields = [layout.view(controls, name) for name in names]
    if fields[0].shape[1] == 0 or any(field.shape[1] != 1 for field in fields[1:]):
        raise ValueError("Trim needs a throttle and scalar surface controls")
    shaft_count = dict(runtime.model.layout.specification).get("shaft", 0)
    if len(shaft_limits_rad_s) != shaft_count:
        raise ValueError("Specify one signed speed interval per shaft")
    for low, high in shaft_limits_rad_s:
        if not math.isfinite(low + high) or not low < high or low <= 0 <= high:
            raise ValueError(
                "Shaft speed bounds must be ordered with a fixed spin direction"
            )

    roll, pitch, heading = to_euler(base.quaternion).unbind(-1)
    alpha = torch.atan2(base.velocity_body[:, 2], base.velocity_body[:, 0])
    initial = [alpha, pitch, fields[0].mean(-1), fields[1][:, 0]]
    bounds = [config.alpha_bounds, (-math.pi / 2, math.pi / 2), (0, 1), (-1, 1)]
    # Match FGTrim's u, w, q axes. Constrain CG down velocity separately
    # because bank and moving fuel CG can make pitch differ from alpha.
    indices = [2, 3, 5, 11]
    labels = ["down_m_s", "u_dot", "w_dot", "q_dot"]
    tolerances = [
        config.vertical_speed_tol,
        config.acceleration_tol,
        config.acceleration_tol,
        config.angular_acceleration_tol,
    ]
    if full:
        initial.extend((roll, fields[2][:, 0], fields[3][:, 0]))
        bounds.extend(((-config.bank_limit, config.bank_limit), (-1, 1), (-1, 1)))
        indices.extend((4, 10, 12))
        labels.extend(("v_dot", "p_dot", "r_dot"))
        tolerances.extend(
            (
                config.acceleration_tol,
                config.angular_acceleration_tol,
                config.angular_acceleration_tol,
            )
        )
    if shaft_count:
        shaft = runtime.model.layout.state_slice("shaft")
        initial.extend(base.systems[:, shaft].unbind(-1))
        bounds.extend(shaft_limits_rad_s)
        indices.extend(range(13 + shaft.start, 13 + shaft.stop))
        labels.extend(f"shaft_dot[{i}]" for i in range(shaft_count))
        tolerances.extend([config.shaft_acceleration_tol] * shaft_count)
    lower, upper = base.data.new_tensor(bounds).unbind(-1)
    tolerance = base.data.new_tensor(tolerances)

    def evaluate(values):
        angle, theta, throttle, pitch_control = values[:, :4].unbind(-1)
        bank = values[:, 4] if full else torch.zeros_like(angle)
        state = base.clone()
        state.velocity_body[:] = torch.stack(
            (speed * angle.cos(), torch.zeros_like(speed), speed * angle.sin()), -1
        )
        state.omega_body.zero_()
        state.quaternion[:] = from_euler(torch.stack((bank, theta, heading), -1))
        if shaft_count:
            state.systems[:, shaft] = values[:, -shaft_count:]
        command = controls.clone()
        layout.view(command, config.throttle)[:] = throttle[:, None]
        layout.view(command, config.pitch)[:, 0] = pitch_control
        if full:
            layout.view(command, config.roll)[:, 0] = values[:, 5]
            layout.view(command, config.yaw)[:, 0] = values[:, 6]
        prepared, rates = sim.initial_rates(state, command)
        return prepared, command, rates[:, indices]

    values, iterations = _bounded_solve(
        lambda point: evaluate(point)[2] / tolerance,
        torch.stack(initial, -1),
        lower,
        upper,
        config.max_iterations,
    )
    state, command, residuals = evaluate(values)
    converged = (residuals.abs() <= tolerance).all(-1)
    return TrimResult(
        state, command, converged, iterations, tuple(labels), residuals, config
    )
