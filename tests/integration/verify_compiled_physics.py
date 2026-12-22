"""PRF-005/006/007, TST-436/439/441. User-run CPU/CUDA compiler checks."""

import os
import unittest
from unittest.mock import patch

import torch
from jsblab.envs import ManagerBasedRlEnv
from jsblab.tasks.registry import load_env_cfg
from jsbsim_torch import FlightState, MassProperties, PhysicsProfiler, Simulation
from jsbsim_torch.compilation import PhysicsCompiler, compiler_scope
from jsbsim_torch.dynamics import StandardAtmosphere
from jsbsim_torch.models import FunctionGraph
from jsbsim_torch.sim import (
    FAULT_CONTROL,
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
)


class CompiledPhysicsTests(unittest.TestCase):
    device = torch.device(os.environ.get("JSBSIM_TORCH_TEST_DEVICE", "cpu"))

    def assert_snapshot_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for name, value in expected.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(actual[name], value, atol=0, rtol=0)
            else:
                self.assertEqual(actual[name], value)

    def test_native_step_parity_fault_isolation_and_restore(self):
        cfg = load_env_cfg("Jsblab-Heading-C172P", play=True)
        cfg.scene.num_envs = 4
        cfg.seed = 100
        env = ManagerBasedRlEnv(cfg, str(self.device))
        self.addCleanup(env.close)
        env.reset()
        sim = env.sim
        commands = []
        for value in (0.0, 0.05, -0.02):
            action = torch.full(
                (env.num_envs, env.num_actions),
                value,
                dtype=env.dtype,
                device=self.device,
            )
            env.action_manager.process_action(action)
            env.action_manager.apply_action()
            commands.append(env.scene.controls.clone())
        commands[1][-1, 0] = torch.nan
        initial = sim.state_dict()

        def advance():
            snapshots = []
            for i, controls in enumerate(commands):
                if i == 2:
                    sim.reset([3])
                    base = sim.base_mass_properties()
                    sim.configure_mass(
                        MassProperties(
                            base.mass[3:4] * 1.01, base.cg_body[3:4], base.inertia[3:4]
                        ),
                        [3],
                    )
                step = sim.step(controls)
                expected = [0, 0, 0, FAULT_CONTROL if i == 1 else 0]
                self.assertEqual(step.fault_codes.tolist(), expected)
                snapshots.append(sim.state_dict())
            return snapshots

        eager = advance()
        sim.load_state_dict(initial)
        profile = PhysicsProfiler(steps=3, warmup_steps=0)
        sim.profiler = profile
        execution = sim.configure_physics(
            commands[0], mode="auto" if self.device.type == "cpu" else "compiled"
        )
        self.assertEqual(execution["effective_mode"], "compiled")
        self.assertEqual(execution["fallbacks"], [])
        report = sim.physics_compilation
        self.assertEqual(profile.measured_steps, 0)
        self.assertTrue(
            {
                "Fuel mass",
                "Air data kernel",
                "Angle of attack",
                "Propulsion loads",
                "Engine demand",
                "Stage rotation",
                "Aerodynamics",
                "Mass fallback",
                "Model validation and dynamics",
            }
            <= set(report["regions"])
        )
        self.assert_snapshot_equal(sim.state_dict(), initial)
        compiled = advance()
        for expected, actual in zip(eager, compiled, strict=True):
            torch.testing.assert_close(
                actual["state"], expected["state"], atol=1e-5, rtol=1e-4
            )
            for key in ("physics_steps", "fault_codes", "initial", "mass", "inertia"):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        self.assertEqual(profile.measured_steps, 3)
        calls = {p["name"]: p["calls_per_step"] for p in profile.summary()["phases"]}
        self.assertEqual(
            calls["Compiled / Propulsion loads"], 4 * sim.config.decimation
        )
        self.assertEqual(calls["Compiled / Aerodynamics"], 4 * sim.config.decimation)
        self.assertNotIn("Propeller", calls)
        sim.load_state_dict(initial)
        for actual, expected in zip(advance(), compiled, strict=True):
            self.assert_snapshot_equal(actual, expected)
        if self.device.type == "cuda":
            sim.load_state_dict(initial)
            with patch(
                "jsbsim_torch.sim.simulation._CudaStep",
                side_effect=RuntimeError("capture unavailable"),
            ):
                fallback = sim.configure_physics(commands[0])
                self.assertEqual(fallback["effective_mode"], "compiled")
                self.assertEqual(fallback["fallbacks"][0]["mode"], "cuda-graph")
                self.assertIn("capture unavailable", fallback["fallbacks"][0]["reason"])
                self.assert_snapshot_equal(sim.state_dict(), initial)
                with self.assertRaisesRegex(RuntimeError, "capture unavailable"):
                    sim.configure_physics(commands[0], mode="cuda-graph")
                self.assertEqual(sim.physics_execution, fallback)
            execution = sim.configure_physics(commands[0])
            self.assertEqual(execution["effective_mode"], "cuda-graph")
            self.assertEqual(execution["fallbacks"], [])
            report = sim.physics_compilation
            self.assertTrue(report["cuda_graph"])
            self.assert_snapshot_equal(sim.state_dict(), initial)
            sim.profiler = PhysicsProfiler(steps=3, warmup_steps=0)
            captured = advance()
            for actual, expected in zip(captured, compiled, strict=True):
                torch.testing.assert_close(
                    actual["state"], expected["state"], atol=1e-5, rtol=1e-4
                )
                for key in (
                    "physics_steps",
                    "fault_codes",
                    "initial",
                    "mass",
                    "inertia",
                ):
                    torch.testing.assert_close(
                        actual[key], expected[key], atol=0, rtol=0
                    )
            calls = {
                p["name"]: p["calls_per_step"] for p in sim.profiler.summary()["phases"]
            }
            self.assertEqual(calls["CUDA graph replay"], 1)
            sim.load_state_dict(initial)
            for actual, expected in zip(advance(), captured, strict=True):
                self.assert_snapshot_equal(actual, expected)
        sim.use_eager_physics()
        self.assertIsNone(sim.physics_compilation)
        sim.load_state_dict(initial)
        for actual, expected in zip(advance(), eager, strict=True):
            self.assert_snapshot_equal(actual, expected)

    def test_generic_component_and_failed_warmup_are_isolated(self):
        state = FlightState.zeros(2, dtype=torch.float64, num_systems=1)
        mass = MassProperties(
            torch.ones(2, dtype=torch.float64),
            torch.zeros_like(state.position_ned),
            torch.eye(3, dtype=torch.float64).expand(2, -1, -1),
        )
        atmosphere = StandardAtmosphere(device="cpu", dtype=torch.float64)

        def read_density(context):
            density = atmosphere(-context.state.position_ned[:, 2]).density
            return ComponentOutput(derivative=density[:, None])

        model = CompositeDynamics(
            [ContinuousComponent("density", 1, read_density)], model_id="density-v1"
        )
        sim = Simulation(state, mass, model=model, model_id=model.model_id)
        initial = sim.state_dict()
        with (
            patch("torch.compile", side_effect=RuntimeError("compile failed")),
            self.assertRaisesRegex(RuntimeError, "compile failed"),
        ):
            sim.compile_physics()
        self.assertIsNone(sim.physics_compilation)
        self.assert_snapshot_equal(sim.state_dict(), initial)
        sim.step()
        expected = sim.read_state().data
        sim.load_state_dict(initial)
        self.assertEqual(
            sim.compile_physics()["regions"],
            ["Atmosphere", "Model validation and dynamics", "Stage rotation"],
        )
        sim.step()
        torch.testing.assert_close(
            sim.read_state().data, expected, atol=1e-10, rtol=1e-10
        )

    def test_auto_fallback_and_strict_modes_leave_live_state_intact(self):
        """PRF-008, TST-443. Auto fallback is restricted to startup probes."""
        state = FlightState.zeros(2, device=self.device, dtype=torch.float64)
        mass = MassProperties(
            torch.ones(2, device=self.device, dtype=state.data.dtype),
            torch.zeros_like(state.position_ned),
            torch.eye(3, device=self.device, dtype=state.data.dtype).expand(2, -1, -1),
        )
        sim = Simulation(state, mass)
        initial = sim.state_dict()
        profile = PhysicsProfiler(steps=1, warmup_steps=0)
        sim.profiler = profile
        with patch("torch.compile", side_effect=RuntimeError("compiler unavailable")):
            result = sim.configure_physics()
            self.assertEqual(result["requested_mode"], "auto")
            self.assertEqual(result["effective_mode"], "eager")
            expected_modes = (
                ["cuda-graph", "compiled"]
                if self.device.type == "cuda"
                else ["compiled"]
            )
            self.assertEqual(
                [entry["mode"] for entry in result["fallbacks"]], expected_modes
            )
            for failure in result["fallbacks"]:
                self.assertIn("compiler unavailable", failure["reason"])
            self.assert_snapshot_equal(sim.state_dict(), initial)
            self.assertEqual(profile.measured_steps, 0)
            self.assertEqual(sim.physics_mode, "eager")
            self.assertIsNone(sim.physics_compilation)
            with self.assertRaisesRegex(RuntimeError, "compiler unavailable"):
                sim.configure_physics(mode="compiled")
            self.assertEqual(sim.physics_execution, result)
            with self.assertRaises(ValueError):
                sim.configure_physics(state.data[:1], mode="auto")
            self.assertEqual(sim.physics_execution, result)
            if self.device.type == "cpu":
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    sim.configure_physics(mode="cuda-graph")
        self.assert_snapshot_equal(sim.state_dict(), initial)
        result["fallbacks"].clear()
        self.assertEqual(len(sim.physics_execution["fallbacks"]), len(expected_modes))
        sim.step()
        self.assertEqual(profile.measured_steps, 1)
        self.assertIsNone(sim.physics_compilation)

        def broken_model(_state, _controls, _time):
            raise RuntimeError("invalid model callback")

        broken = Simulation(state, mass, model=broken_model, model_id="broken-model")
        snapshot = broken.state_dict()
        with self.assertRaisesRegex(RuntimeError, "invalid model callback"):
            broken.configure_physics()
        self.assert_snapshot_equal(broken.state_dict(), snapshot)
        self.assertIsNone(broken.physics_execution)

    def test_xml_graph_mixed_dimensions_and_dependencies(self):
        xml = """<functions>
            <function name="total"><sum><property>curve</property><property>surface</property><property>volume</property></sum></function>
            <function name="curve"><table><independentVar>x</independentVar><tableData>
                0 1
                2 5
            </tableData></table></function>
            <function name="constant"><table><independentVar>x</independentVar><tableData>0 3</tableData></table></function>
            <function name="surface"><table>
                <independentVar lookup="row">x</independentVar><independentVar lookup="column">y</independentVar>
                <tableData>0 2
                0 1 3
                2 5 7</tableData></table></function>
            <function name="volume"><table>
                <independentVar lookup="row">curve</independentVar>
                <independentVar lookup="column">y</independentVar>
                <independentVar lookup="table">z</independentVar>
                <tableData breakPoint="0">0 2
                0 1 3
                5 6 8</tableData>
                <tableData breakPoint="1">0 2
                0 2 4
                5 7 9</tableData>
            </table></function>
        </functions>"""
        graph = FunctionGraph.from_xml(xml, device=self.device, dtype=torch.float64)
        prototype = torch.zeros(5, device=self.device, dtype=torch.float64)
        compiler = PhysicsCompiler()
        for shift in (0.0, 0.25):
            values = prototype.new_tensor([-1.0, 0.5, 1.5, 5.0, torch.nan]) + shift
            inputs = {"x": values, "y": values, "z": values}
            expected = graph.evaluate(inputs, prototype)
            with compiler_scope(compiler):
                actual = graph.evaluate(inputs, prototype)
            torch.testing.assert_close(
                actual, expected, equal_nan=True, atol=1e-10, rtol=1e-10
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
