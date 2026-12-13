"""TST-332: generic contact assembly, analytical RK response and lifecycle."""

import copy
import math

import torch
from generic_fixtures import force_spec
from jsbsim_torch import MassProperties, SimulationConfig
from jsbsim_torch.models import build_simulation
from jsbsim_torch.sim.simulation import FAULT_MODEL
from support import TensorTest


class ContactSimulationTests(TensorTest):
    def spec(self):
        spec = force_spec()
        spec["controls"] = {}
        spec["parameters"] = {}
        spec["components"] = [
            {
                "kind": "point_contact",
                "name": "skids",
                "points": [[0.0, 0.0, 0.0]],
                "stiffness": [1000.0],
                "damping": [20.0],
                "friction": [0.5],
                "slip_speed": [0.1],
                "surface": {"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, -1.0]},
            }
        ]
        return spec

    def build(self, spec=None, n=1, dt=0.002, dtype=torch.float64):
        return build_simulation(
            self.spec() if spec is None else spec,
            n,
            device=self.device,
            dtype=dtype,
            config=SimulationConfig(dt),
        )

    def initialize(self, runtime, position, velocity=0.0):
        state = runtime.simulation.read_state()
        state.position_ned[:, 2] = position
        state.velocity_body[:, 2] = velocity
        runtime.reset(state=state, advance_random=False)

    def test_static_support_balance_both_precisions_and_per_row_stiffness(self):
        for dtype in (torch.float32, torch.float64):
            spec = self.spec()
            spec["components"][0]["stiffness"] = [[1000.0], [2000.0]]
            runtime = self.build(spec, n=2, dtype=dtype)
            expected = self.tensor([9.80665 / 1000, 9.80665 / 2000], dtype)
            self.initialize(runtime, expected)
            for _ in range(10):
                runtime.step()
            self.close(
                runtime.simulation.read_state().position_ned[:, 2],
                expected,
                atol=2e-7,
                rtol=1e-6,
            )
            self.close(
                runtime.simulation.read_state().velocity_body,
                [[0.0, 0.0, 0.0]] * 2,
                atol=2e-7,
            )
            self.close(runtime.simulation.fault_codes, [0, 0], atol=0, rtol=0)

    def test_loaded_oscillator_matches_analytical_solution_and_step_halving(self):
        # m=1, k=1000, c=20: decay=10, damped frequency=30 rad/s.
        t, a, b = 0.1, 0.002, 0.001
        y = math.exp(-10 * t) * (a * math.cos(30 * t) + b * math.sin(30 * t))
        v = math.exp(-10 * t) * (
            (-10 * a + 30 * b) * math.cos(30 * t)
            + (-10 * b - 30 * a) * math.sin(30 * t)
        )
        expected = self.tensor([9.80665 / 1000 + y, v])
        errors = []
        for dt, steps in ((0.004, 25), (0.002, 50)):
            runtime = self.build(dt=dt)
            self.initialize(runtime, 9.80665 / 1000 + a, 0.01)
            for _ in range(steps):
                runtime.step()
            state = runtime.simulation.read_state()
            actual = torch.stack((state.position_ned[0, 2], state.velocity_body[0, 2]))
            errors.append(float(torch.linalg.vector_norm(actual - expected)))
            self.close(runtime.simulation.fault_codes, [0], atol=0, rtol=0)
        self.assertLess(errors[1], errors[0] / 8)
        self.assertLess(errors[1], 2e-7)

    def test_translating_platform_uses_stage_time_and_relative_velocity(self):
        spec = self.spec()
        spec["components"][0]["surface"]["velocity"] = [0.0, 0.0, -0.2]
        runtime = self.build(spec, dt=0.005)
        self.initialize(runtime, 9.80665 / 1000, -0.2)
        for _ in range(20):
            runtime.step()
        state = runtime.simulation.read_state()
        self.close(state.position_ned[:, 2], [9.80665 / 1000 - 0.02], atol=2e-12)
        self.close(state.velocity_body[:, 2], [-0.2], atol=2e-12)
        self.close(runtime.simulation.fault_codes, [0], atol=0, rtol=0)

    def test_separated_contact_does_not_change_ballistic_motion(self):
        runtime = self.build(dt=0.01)
        self.initialize(runtime, -10.0, 1.0)
        for _ in range(10):
            runtime.step()
        state = runtime.simulation.read_state()
        self.close(state.position_ned[:, 2], [-10.0 + 0.1 + 0.5 * 9.80665 * 0.1**2])
        self.close(state.velocity_body[:, 2], [1.0 + 9.80665 * 0.1])

    def test_drop_rebounds_without_material_energy_gain_at_two_step_sizes(self):
        finals = []
        for dt, steps in ((0.002, 160), (0.001, 320)):
            spec = self.spec()
            spec["components"][0]["damping"] = [2.0]
            runtime = self.build(spec, dt=dt)
            self.initialize(runtime, -0.1)
            energies = []
            for _ in range(steps):
                runtime.step()
                state = runtime.simulation.read_state()
                z, v = state.position_ned[0, 2], state.velocity_body[0, 2]
                energies.append(
                    0.5 * v.square() - 9.80665 * z + 500 * z.clamp_min(0).square()
                )
            # Fixed-plane mechanical energy can only dissipate in the exact
            # model. Allow a small numerical impact-event budget, not a claim
            # of fourth-order convergence across the contact discontinuity.
            self.assertLessEqual(float(torch.stack(energies).max()), 0.980665 + 0.005)
            self.assertLess(float(z), -0.02)
            finals.append(torch.stack((z, v)))
            self.close(runtime.simulation.fault_codes, [0], atol=0, rtol=0)
        self.close(finals[0], finals[1], atol=5e-3, rtol=0)

    def test_partial_reset_checkpoint_replay_and_independent_rows(self):
        runtime = self.build(n=2)
        self.initialize(runtime, self.tensor([0.012, 0.015]))
        for _ in range(5):
            runtime.step()
        snapshot = runtime.state_dict()
        runtime.step()
        expected = runtime.simulation.read_state().data
        runtime.load_state_dict(snapshot)
        runtime.step()
        self.close(runtime.simulation.read_state().data, expected, atol=0, rtol=0)
        runtime.reset([1], advance_random=False)
        self.close(
            runtime.simulation.read_state().data[:1], expected[:1], atol=0, rtol=0
        )
        self.close(runtime.simulation.physics_steps, [6, 0], atol=0, rtol=0)
        single = self.build()
        self.initialize(single, 0.012)
        for _ in range(6):
            single.step()
        self.close(single.simulation.read_state().data, expected[:1], atol=1e-12)

    def test_contact_uses_current_reset_boundary_cg(self):
        spec = self.spec()
        spec["components"][0]["points"] = [[1.0, 0.0, 0.0]]
        runtime = self.build(spec)
        self.initialize(runtime, 0.01)

        def output():
            return runtime.model.evaluate_with_mass_properties(
                runtime.simulation.read_state(),
                self.tensor([[]]),
                runtime.simulation.time,
                runtime.simulation.mass_properties(),
            )

        self.close(output().wrench.moment_body, [[0.0, 10.0, 0.0]])
        properties = MassProperties(
            self.tensor([1.0]),
            self.tensor([[1.0, 0.0, 0.0]]),
            self.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]),
        )
        runtime.simulation.configure_mass(properties)
        self.close(output().wrench.moment_body, [[0.0, 0.0, 0.0]])

    def test_nonfinite_contact_load_quarantines_only_affected_row(self):
        spec = self.spec()
        spec["components"][0]["stiffness"] = [[1000.0], [1e308]]
        runtime = self.build(spec, n=2)
        self.initialize(runtime, self.tensor([0.012, 10.0]))
        before = runtime.simulation.read_state().data
        runtime.step()
        self.close(runtime.simulation.fault_codes, [0, FAULT_MODEL], atol=0, rtol=0)
        self.close(runtime.simulation.read_state().data[1:], before[1:], atol=0, rtol=0)
        self.close(runtime.simulation.physics_steps, [1, 0], atol=0, rtol=0)

    def test_strict_schema_rejection_and_contact_configuration_identity(self):
        spec = self.spec()
        candidates = []
        bad = copy.deepcopy(spec)
        bad["components"][0]["brake"] = 1.0
        candidates.append(bad)
        bad = copy.deepcopy(spec)
        bad["components"][0]["surface"]["height"] = 0.0
        candidates.append(bad)
        bad = copy.deepcopy(spec)
        bad["components"][0]["friction"] = [-1.0]
        candidates.append(bad)
        bad = copy.deepcopy(spec)
        bad["components"][0]["points"] = []
        candidates.append(bad)
        bad = copy.deepcopy(spec)
        del bad["components"][0]["surface"]
        candidates.append(bad)
        for candidate in candidates:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                self.build(candidate)
        first = self.build(spec)
        changed = copy.deepcopy(spec)
        changed["components"][0]["stiffness"] = [2000.0]
        other = self.build(changed)
        with self.assertRaises(ValueError):
            other.load_state_dict(first.state_dict())
