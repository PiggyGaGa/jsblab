"""TRM-001–003, TST-402/403. User-run analytic and XML trim checks."""

import math
import unittest

import torch
from jsblab.asset_zoo import load_aircraft
from jsblab.envs import ManagerBasedRlEnv
from jsblab.tasks.registry import load_env_cfg
from jsbsim_torch import FlightState, MassProperties, Simulation, Wrench
from jsbsim_torch.dynamics import FlightEnvironment, WindField
from jsbsim_torch.math.rotation import to_euler
from jsbsim_torch.models import (
    ConfiguredSimulation,
    LevelTrimConfig,
    build_piston_aircraft_simulation,
    solve_level_trim,
)
from jsbsim_torch.sim import (
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
    CounterRandom,
    StateLayout,
)


class LevelTrimTests(unittest.TestCase):
    def analytic_aircraft(self, required_throttle):
        # Independent of JSBSim files, propulsion type and standard FCS names.
        demand = torch.tensor(required_throttle, dtype=torch.float64)
        n = demand.numel()
        initial = FlightState.zeros(n, dtype=demand.dtype)
        initial.velocity_body[:, 0] = 35
        initial.position_ned[:, 2] = -1000
        zero = torch.zeros_like(demand)
        vector = torch.zeros_like(initial.velocity_body)
        mass = MassProperties(
            torch.ones_like(demand),
            vector,
            torch.eye(3, dtype=demand.dtype).expand(n, 3, 3),
        )

        def loads(context):
            power, pitch, roll, yaw = context.controls.unbind(-1)
            bank = to_euler(context.state.quaternion)[:, 0]
            u, _, w = context.state.velocity_body.unbind(-1)
            force = torch.stack(
                (power - demand, bank - 0.04, torch.atan2(w, u) - 0.05), -1
            )
            moment = torch.stack((roll + 0.1, pitch - 0.08, yaw - 0.2), -1)
            return ComponentOutput(wrench=Wrench(force, moment))

        model = CompositeDynamics(
            [ContinuousComponent("airframe", 0, loads)], model_id="analytic"
        )
        sim = Simulation(
            initial, mass, model=model, model_id=model.model_id, gravity_ned=vector
        )
        ids = torch.arange(n)
        return ConfiguredSimulation(
            sim,
            model,
            StateLayout({"power": 1, "tail": 1, "bank": 1, "fin": 1}),
            FlightEnvironment(zero, zero, WindField(vector)),
            None,
            CounterRandom(1, ids),
            (),
            torch.zeros_like(ids),
        )

    def test_full_trim_isolates_infeasible_row_and_preserves_runtime(self):
        runtime = self.analytic_aircraft([0.4, 1.5, 0.9])
        controls = torch.zeros(3, 4, dtype=torch.float64)
        before = runtime.simulation.read_state()
        cfg = LevelTrimConfig(
            throttle="power", pitch="tail", roll="bank", yaw="fin", max_iterations=12
        )
        result = solve_level_trim(runtime, controls, cfg)
        self.assertEqual(result.converged.tolist(), [True, False, True])
        with self.assertRaisesRegex(ValueError, "Row 1"):
            result.require_convergence()
        torch.testing.assert_close(
            result.controls[[0, 2]],
            controls.new_tensor([[0.4, 0.08, -0.1, 0.2], [0.9, 0.08, -0.1, 0.2]]),
            atol=1e-3,
            rtol=0,
        )
        self.assertLessEqual(float(result.controls[1, 0]), 1.0)
        self.assertTrue(torch.equal(before.data, runtime.simulation.read_state().data))
        self.assertFalse(runtime.simulation.physics_steps.any())
        self.assertFalse(controls.any())

    def test_longitudinal_trim_retains_lateral_inputs(self):
        runtime = self.analytic_aircraft([0.7])
        controls = torch.tensor([[0.5, 0, 0.2, -0.4]], dtype=torch.float64)
        cfg = LevelTrimConfig(mode="longitudinal", throttle="power", pitch="tail")
        result = solve_level_trim(runtime, controls, cfg)
        result.require_convergence()
        torch.testing.assert_close(result.controls[:, 2:], controls[:, 2:])
        self.assertEqual(result.residual_names, ("down_m_s", "u_dot", "w_dot", "q_dot"))
        self.assertAlmostEqual(float(to_euler(result.state.quaternion)[0, 0]), 0)

    def test_reject_invalid_conditions_and_bounds(self):
        with self.assertRaises(ValueError):
            LevelTrimConfig(alpha_bounds=(0.1, 0.1))
        with self.assertRaises(ValueError):
            LevelTrimConfig(angular_acceleration_tol=math.nan)
        runtime = self.analytic_aircraft([0.5])
        runtime.environment.wind = WindField(torch.ones(1, 3, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "still air"):
            solve_level_trim(runtime, torch.zeros(1, 4, dtype=torch.float64))


class AircraftTrimIntegrationTests(unittest.TestCase):
    def test_xml_batch_balances_body_and_shaft_with_fuel_flow(self):
        state = FlightState.zeros(2, dtype=torch.float64)
        state.position_ned[:, 2] = state.data.new_tensor([-1000, -1524])
        state.velocity_body[:, 0] = state.data.new_tensor([48, 50])
        config = LevelTrimConfig()
        runtime = build_piston_aircraft_simulation(
            load_aircraft("c172p"),
            state,
            initial_shaft_speed=state.data.new_full((2, 1), 2400 * math.pi / 30),
            locked_surfaces={"fcs/flap-pos-deg": 0.0},
            trim=config,
            trim_controls={"throttle": 0.8, "mixture": 0.8},
        )
        result = runtime.trim_result
        self.assertTrue(result.converged.all())
        sim = runtime.simulation
        initial = sim.read_initial_state()
        checkpoint = runtime.state_dict()
        torch.testing.assert_close(initial.position_ned, state.position_ned)
        torch.testing.assert_close(
            initial.velocity_body.norm(dim=1), state.velocity_body[:, 0]
        )
        self.assertFalse(initial.omega_body.any())
        self.assertFalse(initial.velocity_body[:, 1].any())
        layout = runtime.model.layout
        self.assertTrue((layout.view(initial.systems, "fuel_delivery") > 0).all())
        _, rates = sim.initial_rates(initial, result.controls)
        self.assertLessEqual(float(rates[:, 2].abs().max()), config.vertical_speed_tol)
        self.assertLessEqual(float(rates[:, 3:6].abs().max()), config.acceleration_tol)
        self.assertLessEqual(
            float(rates[:, 10:13].abs().max()), config.angular_acceleration_tol
        )
        shaft_dot = layout.view(rates[:, 13:], "shaft")
        self.assertLessEqual(
            float(shaft_dot.abs().max()), config.shaft_acceleration_tol
        )
        for _ in range(30):
            runtime.step()
        self.assertFalse(sim.fault_codes.any())
        final = sim.read_state()
        self.assertLess(
            float((final.velocity_body - initial.velocity_body).abs().max()), 0.01
        )
        self.assertLess(float(final.omega_body.abs().max()), 1e-3)
        self.assertLess(
            float((final.position_ned[:, 2] - initial.position_ned[:, 2]).abs().max()),
            0.01,
        )
        incompatible = dict(
            checkpoint, trim_controls=checkpoint["trim_controls"] + 0.01
        )
        with self.assertRaisesRegex(ValueError, "trim operating point"):
            runtime.load_state_dict(incompatible)
        torch.testing.assert_close(sim.read_state().data, final.data)
        runtime.load_state_dict(checkpoint)
        torch.testing.assert_close(sim.read_state().data, initial.data)

    def test_registered_trim_task_restores_state_and_controls_on_partial_reset(self):
        self.assertIsNone(
            load_env_cfg("Jsblab-Heading-C172P").scene.entities["aircraft"].trim
        )
        cfg = load_env_cfg("Jsblab-Heading-Trim-C172P", play=True)
        cfg.scene.num_envs = 2
        env = ManagerBasedRlEnv(cfg, "cpu")
        self.addCleanup(env.close)
        env.reset()
        initial = env.read_state()
        controls = env.scene.controls.clone()
        result = env.runtime.trim_result
        torch.testing.assert_close(controls, result.controls)
        self.assertEqual(result.summary(env.runtime)["rows"], 2)
        env.step(torch.zeros(2, 3))
        torch.testing.assert_close(env.scene.controls, controls)
        self.assertLess(float(env.read_state().omega_body.abs().max()), 1e-3)
        env.step(torch.full((2, 3), 0.1))
        previous = env.read_state()
        commands = env.scene.controls.clone()
        env.reset(env_ids=torch.tensor([1]))
        torch.testing.assert_close(env.read_state().data[1], initial.data[1])
        torch.testing.assert_close(env.scene.controls[1], controls[1])
        torch.testing.assert_close(env.read_state().data[0], previous.data[0])
        torch.testing.assert_close(env.scene.controls[0], commands[0])
