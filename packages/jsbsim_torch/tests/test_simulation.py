"""TST-309: analytic motion, RK4 convergence, batching, reset and fault isolation."""

import math

import torch
from jsbsim_torch import (
    FlightState,
    MassProperties,
    ModelOutput,
    Simulation,
    SimulationConfig,
    Wrench,
)
from jsbsim_torch.models import FunctionGraph
from jsbsim_torch.sim import FAULT_CONTROL, FAULT_MODEL, FAULT_STATE
from support import TensorTest


def force_from_controls(state, controls, time):
    return ModelOutput(
        Wrench(controls[:, :3], torch.zeros_like(state.omega_body)),
        torch.zeros_like(state.systems),
    )


class SimulationTests(TensorTest):
    def test_selected_state_snapshot_is_owned_and_ordered(self):
        """VIS-003, TST-372: subset readback without exposing mutable state."""
        state = self.state()
        state.data[:, 0] = self.tensor([10.0, 20.0, 30.0, 40.0])
        sim = self.simulation(state=state)
        selected = sim.read_state([3, 1])
        self.assertEqual(selected.data.device, state.data.device)
        self.assertEqual(selected.data.dtype, state.data.dtype)
        self.close(selected.position_ned[:, 0], [40.0, 20.0])
        selected.data.zero_()
        self.close(sim.read_state().position_ned[:, 0], [10.0, 20.0, 30.0, 40.0])
        mask = torch.tensor([False, True, False, True], device=self.device)
        self.close(sim.read_state(mask).position_ned[:, 0], [20.0, 40.0])
        saved = sim.read_state([1])
        sim.step()
        sim.reset([1])
        self.close(saved.position_ned[:, 0], [20.0])
        with self.assertRaises(ValueError):
            sim.read_state([])
        with self.assertRaises((ValueError, IndexError)):
            sim.read_state([4])

    def state(self, n=4, systems=0, dtype=torch.float64):
        return FlightState.zeros(
            n, num_systems=systems, device=self.device, dtype=dtype
        )

    def properties(self, n=4, masses=None, dtype=torch.float64):
        mass = (
            torch.ones(n, device=self.device, dtype=dtype)
            if masses is None
            else self.tensor(masses, dtype)
        )
        return MassProperties(
            mass,
            torch.zeros((n, 3), device=self.device, dtype=dtype),
            torch.eye(3, device=self.device, dtype=dtype).expand(n, 3, 3),
        )

    def simulation(
        self,
        state=None,
        properties=None,
        model=None,
        dt=0.01,
        decimation=1,
        gravity=None,
    ):
        state = self.state() if state is None else state
        n = state.data.shape[0]
        properties = (
            self.properties(n, dtype=state.data.dtype)
            if properties is None
            else properties
        )
        if gravity is None:
            gravity = torch.zeros((n, 3), device=self.device, dtype=state.data.dtype)
        return Simulation(
            state,
            properties,
            model=model,
            model_id="test-model/v1" if model else None,
            config=SimulationConfig(dt, decimation),
            gravity_ned=gravity,
        )

    def test_ballistic_trajectory_and_control_clock(self):
        gravity = self.tensor([[0.0, 0.0, 9.80665]]).expand(4, 3)
        sim = self.simulation(gravity=gravity, decimation=10)
        for _ in range(10):
            sim.step()
        state = sim.read_state()
        self.close(state.position_ned[:, 2], [4.903325] * 4)
        self.close(state.velocity_body[:, 2], [9.80665] * 4)
        self.close(sim.time, [1.0] * 4)
        self.assertEqual(sim.config.control_dt, 0.1)

    def test_per_environment_mass_and_single_batch_agreement(self):
        properties = self.properties(3, [1.0, 2.0, 4.0])
        sim = self.simulation(
            self.state(3), properties, force_from_controls, dt=0.1, decimation=10
        )
        controls = self.tensor([[4.0, 0.0, 0.0]]).expand(3, 3)
        sim.step(controls)
        self.close(sim.read_state().position_ned[:, 0], [2.0, 1.0, 0.5])
        single = self.simulation(
            self.state(1),
            self.properties(1),
            force_from_controls,
            dt=0.1,
            decimation=10,
        )
        single.step(controls[:1])
        self.close(single.read_state().data, sim.read_state().data[:1])

    def test_free_rotation_preserves_inertial_translation_and_quaternion_norm(self):
        state = self.state(1)
        state.velocity_body[:, 0] = 1.0
        state.omega_body[:, 2] = 1.0
        sim = self.simulation(state, dt=0.01, decimation=10)
        for _ in range(40):
            sim.step()
        result = sim.read_state()
        self.close(result.position_ned, [[4.0, 0.0, 0.0]], atol=2e-8)
        self.close(
            result.quaternion, [[math.cos(2.0), 0.0, 0.0, math.sin(2.0)]], atol=2e-9
        )
        self.close(
            torch.linalg.vector_norm(result.quaternion, dim=-1), [1.0], atol=2e-14
        )

    def test_rk4_step_halving_on_coupled_oscillator(self):
        def spring(state, controls, time):
            return ModelOutput(
                Wrench(-state.position_ned, torch.zeros_like(state.omega_body)),
                torch.zeros_like(state.systems),
            )

        errors = []
        for dt in (0.1, 0.05):
            state = self.state(1)
            state.position_ned[:, 0] = 1.0
            sim = self.simulation(state, model=spring, dt=dt)
            for _ in range(round(2 / dt)):
                sim.step()
            result = sim.read_state()
            error = torch.stack(
                (
                    result.position_ned[0, 0] - math.cos(2),
                    result.velocity_body[0, 0] + math.sin(2),
                )
            )
            errors.append(float(torch.linalg.vector_norm(error)))
        self.assertGreater(errors[0] / errors[1], 12.0)
        self.assertLess(errors[0] / errors[1], 20.0)

    def test_generic_expression_model_drives_runtime(self):
        graph = FunctionGraph.from_xml(
            """<functions><function name="force">
            <product><value>-2</value><property>position/x-m</property></product>
            </function></functions>""",
            device=self.device,
            dtype=torch.float64,
        )

        def model(state, controls, time):
            force_x = graph.evaluate({"position/x-m": state.position_ned[:, 0]}, time)[
                "force"
            ]
            force = torch.stack(
                (force_x, torch.zeros_like(force_x), torch.zeros_like(force_x)), -1
            )
            return ModelOutput(Wrench(force, torch.zeros_like(force)), state.systems)

        state = self.state(2)
        state.position_ned[:, 0] = self.tensor([1.0, 2.0])
        sim = self.simulation(state, model=model, dt=0.01, decimation=10)
        sim.step()
        self.close(
            sim.read_state().position_ned[:, 0],
            [math.cos(math.sqrt(2) * 0.1), 2 * math.cos(math.sqrt(2) * 0.1)],
            atol=1e-9,
        )

    def test_system_state_is_evaluated_at_each_stage(self):
        def decay_force(state, controls, time):
            force = torch.cat(
                (state.systems[:, :1], torch.zeros_like(state.position_ned[:, 1:])), -1
            )
            return ModelOutput(Wrench(force, torch.zeros_like(force)), -state.systems)

        state = self.state(1, systems=1)
        state.systems[:, 0] = 1.0
        sim = self.simulation(state, model=decay_force, dt=0.01, decimation=10)
        for _ in range(10):
            sim.step()
        result = sim.read_state()
        self.close(result.systems, [[math.exp(-1)]], atol=1e-9)
        self.close(result.velocity_body[:, 0], [1 - math.exp(-1)], atol=1e-9)
        self.close(result.position_ned[:, 0], [math.exp(-1)], atol=1e-9)

    def test_time_dependent_force_uses_stage_time(self):
        def ramp_force(state, controls, time):
            zero = torch.zeros_like(time)
            force = torch.stack((time, zero, zero), -1)
            return ModelOutput(Wrench(force, torch.zeros_like(force)), state.systems)

        sim = self.simulation(self.state(1), model=ramp_force, dt=0.2, decimation=5)
        sim.step()
        self.close(sim.read_state().velocity_body[:, 0], [0.5])
        self.close(sim.read_state().position_ned[:, 0], [1 / 6])

    def test_partial_reset_preserves_unselected_trajectories_and_parameters(self):
        def model(state, controls, time):
            return ModelOutput(
                Wrench(controls, torch.zeros_like(controls)),
                torch.ones_like(state.systems),
            )

        state = self.state(systems=2)
        state.systems[:] = self.tensor([[1.0, 2.0]]).expand(4, 2)
        sim = self.simulation(state, model=model)
        baseline = self.simulation(state, model=model)
        controls = self.tensor(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        )
        for _ in range(5):
            sim.step(controls)
            baseline.step(controls)
        sim.reset(self.tensor([False, True, False, True], torch.bool))
        self.close(sim.read_state().systems[[1, 3]], [[1.0, 2.0], [1.0, 2.0]])
        for _ in range(2):
            sim.step(controls)
            baseline.step(controls)
        self.close(sim.read_state().data[[0, 2]], baseline.read_state().data[[0, 2]])
        self.close(sim.time, [0.07, 0.02, 0.07, 0.02])
        self.close(sim.mass_properties().mass, [1.0] * 4)
        before = sim.read_state().data
        sim.reset([])
        self.close(sim.read_state().data, before)

    def test_nonfinite_integrator_state_is_quarantined_per_environment(self):
        state = self.state(2)
        state.velocity_body[:, 0] = self.tensor([1.0, 1e308])
        sim = self.simulation(state, dt=1.0)
        result = sim.step()
        self.assertEqual(int(result.fault_codes[1]), FAULT_STATE)
        self.close(sim.time, [1.0, 0.0])
        self.close(sim.read_state().position_ned[:, 0], [1.0, 0.0])
        self.assertTrue(bool(torch.isfinite(sim.read_state().data).all()))

    def test_nonfinite_control_and_model_fault_latch_and_recovery(self):
        def model(state, controls, time):
            force = controls.clone()
            force = torch.where(controls[:, :1] == 777, torch.nan, force)
            return ModelOutput(Wrench(force, torch.zeros_like(force)), state.systems)

        sim = self.simulation(model=model, decimation=2)
        controls = self.tensor(
            [[1.0, 0.0, 0.0], [torch.nan, 0.0, 0.0], [777.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        )
        result = sim.step(controls)
        self.close(
            result.fault_codes, [0, FAULT_CONTROL, FAULT_MODEL, 0], atol=0, rtol=0
        )
        self.close(sim.time, [0.02, 0.0, 0.0, 0.02])
        self.assertTrue(bool(torch.isfinite(sim.read_state().data).all()))
        controls.zero_()
        sim.step(controls)
        self.close(sim.time, [0.04, 0.0, 0.0, 0.04])
        sim.reset([1, 2])
        sim.step(controls)
        self.close(sim.time, [0.06, 0.02, 0.02, 0.06])
        self.assertFalse(bool(sim.fault_codes.any()))

    def test_readers_are_owned_and_refresh_has_no_side_effects(self):
        state = self.state()
        sim = self.simulation(state)
        state.data.zero_()
        view = sim.read_state()
        view.data.zero_()
        before = sim.state_dict()
        for _ in range(3):
            readings = sim.refresh()
            readings["velocity_ned"].fill_(42.0)
        self.close(sim.read_state().data, before["state"])
        self.close(sim.time, [0.0] * 4)

    def test_snapshot_resume_and_transactional_rejection(self):
        sim = self.simulation(model=force_from_controls)
        controls = self.tensor([[1.0, 0.0, 0.0]]).expand(4, 3)
        sim.step(controls)
        snapshot = sim.state_dict()
        sim.step(controls)
        expected = sim.read_state().data
        sim.load_state_dict(snapshot)
        sim.step(controls)
        self.close(sim.read_state().data, expected)
        invalid = dict(snapshot, model_id="different-model")
        with self.assertRaises(ValueError):
            sim.load_state_dict(invalid)
        self.close(sim.read_state().data, expected)
        with self.assertRaises(ValueError):
            sim.reset([1, 1])
        self.close(sim.read_state().data, expected)
        with self.assertRaises(TypeError):
            sim.reset([1.5])
        self.close(sim.read_state().data, expected)
        invalid = sim.state_dict()
        invalid["state"][:, 6:10] *= 2
        with self.assertRaises(ValueError):
            sim.load_state_dict(invalid)
        self.close(sim.read_state().data, expected)

    def test_float32_and_parameter_changes_only_at_reset_boundary(self):
        sim = self.simulation(self.state(dtype=torch.float32))
        sim.step()
        self.assertEqual(sim.read_state().data.dtype, torch.float32)
        with self.assertRaises(ValueError):
            sim.configure_mass(self.properties(dtype=torch.float32))
        sim.reset([0])
        sim.configure_mass(self.properties(1, [2.0], dtype=torch.float32), [0])
        self.close(sim.mass_properties().mass, [2.0, 1.0, 1.0, 1.0])

    def test_invalid_clock_dtype_and_initial_quaternion(self):
        for dt, decimation in (
            (0.0, 1),
            (-1.0, 1),
            (0.01, 0),
            (0.01, 1.5),
            (torch.inf, 1),
        ):
            with self.assertRaises(ValueError):
                SimulationConfig(dt, decimation)
        with self.assertRaises(ValueError):
            SimulationConfig.from_periods(0.03, 0.1)
        self.assertEqual(SimulationConfig.from_periods(0.01, 0.1).decimation, 10)
        state = self.state()
        state.quaternion.zero_()
        with self.assertRaises(ValueError):
            self.simulation(state)
        sim = self.simulation()
        with self.assertRaises(ValueError):
            sim.step(self.tensor([[0.0, 0.0, 0.0]] * 4, torch.float32))
