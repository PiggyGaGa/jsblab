"""TST-357: compare a short powered C172P trace with pinned native JSBSim."""

import argparse
import json
import math
from pathlib import Path

import jsbsim_torch
import torch
from jsbsim_torch.dynamics.state import FlightState
from jsbsim_torch.math.rotation import from_euler
from jsbsim_torch.math.units import FT_TO_M, LB_TO_KG
from jsbsim_torch.models import build_piston_aircraft_simulation, load_aircraft_xml
from jsbsim_torch.sim import SimulationConfig

_BASELINE = "66f7fafc07fe13e7ede9db20873030fed2881713"


def compare(reference: dict) -> dict:
    if reference["upstream"]["commit"] != _BASELINE:
        raise ValueError(
            "C172P reference must come from the pinned JSBSim v1.3.3 commit."
        )
    case = reference["c172p"]
    samples = case["samples"]
    if len(samples) != 13:
        raise ValueError(
            "Native C172P trace must contain the initial state and 12 physical steps."
        )
    source_root = Path(jsbsim_torch.__file__).parent / "assets"
    aircraft = load_aircraft_xml("aircraft/c172p/c172p.xml", asset_root=source_root)
    documents = (aircraft.aircraft, *aircraft.references.values())
    hashes = {
        document.path.relative_to(source_root.resolve()).as_posix(): document.sha256
        for document in documents
    }
    if hashes != case["sources"]:
        raise ValueError(
            "Native reference and backend use different aircraft XML bytes."
        )

    initial = samples[0]
    body = FlightState.zeros(1, dtype=torch.float64)
    body.position_ned[:, 2] = -initial["altitude_ft"] * FT_TO_M
    body.velocity_body[:] = body.data.new_tensor(initial["velocity_fps"]) * FT_TO_M
    body.omega_body[:] = body.data.new_tensor(initial["rates_rad_s"])
    body.quaternion[:] = from_euler(body.data.new_tensor([[0, 0, 1.5 * math.pi]]))
    runtime = build_piston_aircraft_simulation(
        aircraft,
        body,
        initial_shaft_speed=body.data.new_tensor(
            [[initial["shaft_rpm"] * math.pi / 30]]
        ),
        initial_fuel=body.data.new_tensor([initial["fuel_lb"]]) * LB_TO_KG,
        locked_surfaces={"fcs/flap-pos-deg": 0.0},
        config=SimulationConfig(dt=case["physics_dt"]),
    )
    controls = body.data.new_zeros((1, runtime.controls.size))
    for name in ("throttle", "mixture"):
        runtime.controls.view(controls, name)[:] = case[name]

    computed = []
    for step in range(len(samples)):
        if step:
            state = runtime.step(controls)
            if state.fault_codes.item():
                raise RuntimeError(
                    f"C172P backend fault at physical step {len(computed)}."
                )
        state = runtime.simulation.read_state()
        shaft_absolute = runtime.model.layout.view(state.systems, "shaft")[0, 0]
        # C172P's source mount is aligned with FRD X and has positive spin.
        shaft_rpm = (shaft_absolute - state.omega_body[0, 0]) * (30 / math.pi)
        fuel = runtime.model.layout.view(state.systems, "fuel")[0, :2] / LB_TO_KG
        computed.append(
            {
                "altitude_ft": -state.position_ned[0, 2].item() / FT_TO_M,
                "velocity_fps": (state.velocity_body[0] / FT_TO_M).tolist(),
                "rates_rad_s": state.omega_body[0].tolist(),
                "shaft_rpm": shaft_rpm.item(),
                "fuel_lb": fuel.tolist(),
            }
        )

    def metric(field: str, tolerance: float, *, burn: bool = False) -> dict:
        actual = torch.tensor(
            [sample[field] for sample in computed], dtype=torch.float64
        )
        expected = torch.tensor(
            [sample[field] for sample in samples], dtype=torch.float64
        )
        if burn:
            actual = actual[0] - actual
            expected = expected[0] - expected
        error = (actual - expected).abs().max().item()
        return {
            "max_abs_error": error,
            "abs_tolerance": tolerance,
            "passed": math.isfinite(error) and error <= tolerance,
        }

    metrics = {
        "altitude_ft": metric("altitude_ft", 3.0),
        "velocity_fps": metric("velocity_fps", 8.0),
        "rates_rad_s": metric("rates_rad_s", 0.8),
        "shaft_rpm": metric("shaft_rpm", 250.0),
        "tank_burn_lb": metric("fuel_lb", 0.003, burn=True),
    }
    metrics["both_tanks_consumed"] = {
        "passed": all(
            last < first
            for first, last in zip(
                computed[0]["fuel_lb"], computed[-1]["fuel_lb"], strict=True
            )
        ),
    }
    return {
        "status": "passed"
        if all(value["passed"] for value in metrics.values())
        else "failed",
        "case": "short open-loop C172P",
        "backend_model_id": runtime.simulation.model_id,
        "metrics": metrics,
        "native": case,
        "backend": computed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.reference.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"C172P trace {result['status']}: {args.output}")
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
