"""TST-316: configurable continuous actuator arrays, physical inputs and reset."""

import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig
from jsbsim_torch.dynamics import FirstOrderActuatorBank
from jsbsim_torch.sim import ComponentOutput, CompositeDynamics, ContinuousComponent
from support import TensorTest


class ActuatorBankTests(TensorTest):
    def bank(self, tau=None):
        tau = self.tensor([[0.5, 1.0], [0.25, 2.0]]) if tau is None else tau
        return FirstOrderActuatorBank(
            tau,
            torch.full_like(tau, -2.0),
            torch.full_like(tau, 2.0),
            torch.full_like(tau, 10.0),
        )

    def test_per_environment_and_channel_parameters(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                bank = self.bank(self.tensor([[0.5, 1.0], [0.25, 2.0]], dtype))
                result = bank.derivative(
                    self.tensor([[0.0, 0.0], [0.0, 0.0]], dtype),
                    self.tensor([[1.0, -1.0], [0.5, 1.0]], dtype),
                )
                self.close(result, [[2.0, -1.0], [2.0, 0.5]])
                self.assertEqual((bank.num_envs, bank.width), (2, 2))

    def test_command_saturation_rate_limit_and_boundary_recovery(self):
        bank = FirstOrderActuatorBank(
            self.tensor([[1.0, 1.0]]),
            self.tensor([[-1.0, -1.0]]),
            self.tensor([[1.0, 1.0]]),
            self.tensor([[0.2, 0.2]]),
        )
        self.close(
            bank.derivative(self.tensor([[0.25, -0.25]]), self.tensor([[10.0, -10.0]])),
            [[0.2, -0.2]],
        )
        self.close(
            bank.derivative(self.tensor([[1.0, -1.0]]), self.tensor([[10.0, -10.0]])),
            [[0.0, 0.0]],
        )
        position = self.tensor([[2.0, -2.0]])
        self.close(
            bank.derivative(position, self.tensor([[10.0, -10.0]])), [[-0.2, 0.2]]
        )
        self.close(position, [[2.0, -2.0]])

    def test_parameter_input_mutation_does_not_change_bank(self):
        tau = self.tensor([[0.5]])
        bank = self.bank(tau)
        tau.fill_(99.0)
        self.close(bank.derivative(self.tensor([[0.0]]), self.tensor([[1.0]])), [[2.0]])

    def test_nonfinite_input_is_reported_per_channel(self):
        bank = self.bank()
        state = self.tensor([[0.0, torch.nan], [0.0, 0.0]])
        command = self.tensor([[1.0, 0.0], [torch.inf, 1.0]])
        result = bank.derivative(state, command)
        self.close(result[0, :1], [2.0])
        self.close(result[1, 1:], [0.5])
        self.assertTrue(bool(torch.isnan(result[0, 1])))
        self.assertTrue(bool(torch.isnan(result[1, 0])))

    def test_invalid_parameters_are_rejected_during_construction(self):
        for tau, lower, upper, rate in (
            (0.0, -1.0, 1.0, 1.0),
            (-1.0, -1.0, 1.0, 1.0),
            (1.0, 2.0, 1.0, 1.0),
            (1.0, -1.0, 1.0, 0.0),
            (1.0, -1.0, 1.0, torch.inf),
            (torch.nan, -1.0, 1.0, 1.0),
        ):
            with (
                self.subTest(parameters=(tau, lower, upper, rate)),
                self.assertRaises(ValueError),
            ):
                FirstOrderActuatorBank(
                    *(self.tensor([[value]]) for value in (tau, lower, upper, rate))
                )
        with self.assertRaises(ValueError):
            self.bank(self.tensor([1.0, 2.0]))

    def test_state_command_shape_and_dtype_are_explicit(self):
        bank = self.bank()
        with self.assertRaises(ValueError):
            bank.derivative(self.tensor([[0.0, 0.0]]), self.tensor([[1.0, 1.0]]))
        with self.assertRaises(ValueError):
            bank.derivative(
                self.tensor([[0.0, 0.0], [0.0, 0.0]]),
                self.tensor([[1.0, 1.0], [1.0, 1.0]], torch.float32),
            )

    def test_composed_step_response_and_partial_reset_match_closed_form(self):
        tau = self.tensor([[0.5], [1.0]])
        bank = FirstOrderActuatorBank(
            tau,
            torch.zeros_like(tau),
            torch.ones_like(tau),
            torch.full_like(tau, 100.0),
        )
        component = ContinuousComponent(
            "actuators",
            bank.width,
            lambda context: ComponentOutput(
                derivative=bank.derivative(context.local_state, context.controls)
            ),
        )
        model = CompositeDynamics(
            [component], model_id="synthetic-actuator-response-v1"
        )
        initial = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        props = MassProperties(
            self.tensor([1.0, 1.0]),
            self.tensor([[0.0, 0.0, 0.0]] * 2),
            torch.eye(3, device=self.device, dtype=torch.float64).expand(2, 3, 3),
        )
        sim = Simulation(
            initial,
            props,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(0.01, 10),
            gravity_ned=torch.zeros_like(initial.position_ned),
        )
        for _ in range(10):
            sim.step(torch.ones_like(tau))
        expected = 1 - torch.exp(-1 / tau)
        self.close(
            model.layout.view(sim.read_state().systems, "actuators"),
            expected,
            atol=2e-9,
        )
        before = sim.read_state().data.clone()
        sim.reset([1])
        self.close(sim.read_state().data[:1], before[:1])
        self.close(
            model.layout.view(sim.read_state().systems, "actuators")[1:], [[0.0]]
        )
        self.close(sim.time, [1.0, 0.0])
