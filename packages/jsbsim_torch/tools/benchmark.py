"""TST-310: opt-in zero-wrench six-DOF throughput; execute only at user's choice."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
from jsbsim_torch import FlightState, MassProperties, Simulation, SimulationConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--physics-steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/backend-tests/benchmark.json")
    )
    args = parser.parse_args()
    if args.num_envs < 1 or args.physics_steps < 1 or args.warmup < 0:
        parser.error("num-envs/physics-steps must be positive, warmup nonnegative")
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    state = FlightState.zeros(args.num_envs, device=device, dtype=dtype)
    state.velocity_body[:, 0] = 30.0
    properties = MassProperties(
        torch.ones(args.num_envs, device=device, dtype=dtype),
        torch.zeros((args.num_envs, 3), device=device, dtype=dtype),
        torch.eye(3, device=device, dtype=dtype).expand(args.num_envs, 3, 3),
    )
    sim = Simulation(
        state,
        properties,
        config=SimulationConfig(decimation=1),
        gravity_ned=torch.zeros_like(state.position_ned),
    )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(args.warmup):
        sim.step()
    sim.reset()
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(args.physics_steps):
        sim.step()
    synchronize()
    elapsed = time.perf_counter() - started
    faulted_envs = int((sim.fault_codes != 0).sum().item())
    reset_started = time.perf_counter()
    sim.reset(torch.arange(0, args.num_envs, 2, device=device))
    synchronize()
    reset_seconds = time.perf_counter() - reset_started
    report = {
        "model": "generic zero-wrench local six-DOF, no aircraft/aerodynamics/propulsion",
        "integration": "RK4, dt=1/60, decimation=1, eager, no autograd",
        "device": str(device),
        "dtype": args.dtype,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        "num_envs": args.num_envs,
        "physics_steps": args.physics_steps,
        "warmup": args.warmup,
        "elapsed_seconds": elapsed,
        "env_physics_steps_per_second": args.num_envs * args.physics_steps / elapsed,
        "half_batch_reset_seconds": reset_seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "faulted_envs": faulted_envs,
        "validation": "Timing only; no JSBSim speedup or flight-model accuracy claim",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["faulted_envs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
