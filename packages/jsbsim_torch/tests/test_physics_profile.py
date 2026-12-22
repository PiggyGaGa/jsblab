"""PRF-001, TST-428. Per-batch accounting independent of aircraft or viewers."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import torch
from jsbsim_torch import (
    FlightState,
    MassProperties,
    PhysicsProfiler,
    Simulation,
    SimulationConfig,
    physics_region,
)
from jsbsim_torch.sim import ComponentOutput, CompositeDynamics, ContinuousComponent
from support import TensorTest


class PhysicsProfileTests(TensorTest):
    def test_nested_region_accounting_and_failed_sample(self):
        fake = SimpleNamespace(
            device=torch.device("cpu"),
            dtype=torch.float32,
            num_envs=2,
            model_id="mock",
            config=SimulationConfig(dt=0.01, decimation=1),
        )
        profile = PhysicsProfiler(steps=1, warmup_steps=1)
        with profile.measure_step(fake):
            pass
        with (
            self.assertRaisesRegex(ValueError, "aborted"),
            profile.measure_step(fake),
            physics_region("discarded"),
        ):
            raise ValueError("aborted")
        self.assertEqual(profile.measured_steps, 0)
        with (
            patch(
                "jsbsim_torch.profiling.time.perf_counter_ns",
                side_effect=[0, 1000000, 2000000, 5000000, 6000000, 7000000],
            ),
            profile.measure_step(fake),
            physics_region("model"),
            physics_region("child"),
        ):
            pass
        report = profile.summary()
        self.assertEqual(report["mean_ms"], 7)
        self.assertEqual(report["p95_ms"], 7)
        self.assertEqual(
            {item["name"]: item["self_ms_per_step"] for item in report["phases"]},
            {"model": 2, "child": 3, "Step overhead": 2},
        )
        self.assertTrue(report["complete"])
        self.assertAlmostEqual(sum(x["percent"] for x in report["phases"]), 100)
        json.dumps(report, allow_nan=False)

    def test_batched_profile_preserves_state_and_counts_components(self):
        state = FlightState.zeros(2, device=self.device, dtype=torch.float64)
        mass = MassProperties(
            self.tensor([1.0, 2.0]),
            torch.zeros_like(state.position_ned),
            torch.eye(3, dtype=torch.float64, device=self.device).expand(2, 3, 3),
        )

        def evaluate(_context):
            with physics_region("Custom load"):
                return ComponentOutput()

        model = CompositeDynamics(
            [ContinuousComponent("load", 0, evaluate)], model_id="profile-test"
        )
        sim = Simulation(
            state,
            mass,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(dt=0.01, decimation=2),
        )
        initial = sim.state_dict()
        for _ in range(4):
            sim.step()
        reference = sim.read_state().data
        sim.load_state_dict(initial)
        profile = PhysicsProfiler(steps=2, warmup_steps=1, record_functions=True)
        sim.profiler = profile
        for _ in range(4):
            sim.step()
        report = profile.summary()
        self.assertEqual(report["measured_steps"], 2)
        self.assertEqual(report["warmed_steps"], 1)
        counts = {row["name"]: row["calls_per_step"] for row in report["phases"]}
        self.assertEqual(counts["RK4 integration"], 2)
        self.assertEqual(counts["Rigid body dynamics"], 8)
        self.assertEqual(counts["Component / load"], 8)
        self.assertEqual(counts["Custom load"], 8)
        self.assertNotIn("Propeller", counts)
        self.assertEqual(
            report["clock"], "cuda_stream" if self.device.type == "cuda" else "host"
        )
        self.assertTrue(torch.equal(reference, sim.read_state().data))
        self.assertEqual(set(sim.state_dict()), set(initial))
        self.assertAlmostEqual(
            sum(row["self_ms_per_step"] for row in report["phases"]),
            report["mean_ms"],
            places=5,
        )

    def test_disabled_and_early_stop(self):
        for options in ({"steps": 0}, {"warmup_steps": -1}, {"steps": True}):
            with self.assertRaises(ValueError):
                PhysicsProfiler(**options)
        with (
            patch("jsbsim_torch.profiling.time.perf_counter_ns") as clock,
            physics_region("outside"),
        ):
            clock.assert_not_called()
        profile = PhysicsProfiler()
        profile.stop()
        self.assertFalse(profile.active)
        self.assertFalse(profile.complete)
        self.assertIsNone(profile.summary()["mean_ms"])
