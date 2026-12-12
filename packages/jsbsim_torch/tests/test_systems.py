"""TST-324: state-space/filter identities, PID behavior and explicit delay."""

import math

import torch

from jsbsim_torch.dynamics import DelayLine, LinearStateSpace, PIDController, deadband, hysteresis
from support import TensorTest


class SystemTests(TensorTest):
    def lag(self, dtype=torch.float64):
        return LinearStateSpace(self.tensor([[[-.5]]], dtype), self.tensor([[[.5]]], dtype),
                                self.tensor([[[1.]]], dtype), self.tensor([[[0.]]], dtype))

    def pid(self, kp=2., ki=3., kd=4., tau=0., lower=-100., upper=100.):
        return PIDController(*(self.tensor([[x]]) for x in (kp, ki, kd, tau, lower, upper)))

    def test_continuous_state_space_known_derivative_and_feedthrough(self):
        system = LinearStateSpace(self.tensor([[[-1., 0.], [0., -2.]]]), self.tensor([[[1.], [2.]]]),
                                   self.tensor([[[3., 4.]]]), self.tensor([[[5.]]]))
        state, value = self.tensor([[1., 2.]]), self.tensor([[3.]])
        self.close(system.derivative(state, value), [[2., 2.]])
        self.close(system.output(state, value), [[26.]])
        self.close(state, [[1., 2.]])

    def test_zoh_first_order_step_and_pretransition_output(self):
        block = self.lag().discretize(.1)
        state, command = self.tensor([[0.]]), self.tensor([[1.]])
        for _ in range(10):
            state, output = block.advance(state, command)
        self.close(state, [[1-math.exp(-.5)]])
        self.close(output, [[1-math.exp(-.45)]])

    def test_zoh_integrator_and_second_order_polynomial(self):
        # x''=u: exact ZOH gives position=.5*t^2 and velocity=t.
        system = LinearStateSpace(self.tensor([[[0., 1.], [0., 0.]]]), self.tensor([[[0.], [1.]]]),
                                   self.tensor([[[1., 0.], [0., 1.]]]), self.tensor([[[0.], [0.]]]))
        block = system.discretize(.1)
        state = self.tensor([[0., 0.]])
        for _ in range(10):
            state, _ = block.advance(state, self.tensor([[1.]]))
        self.close(state, [[.5, 1.]])

    def test_bilinear_known_coefficients(self):
        # H(s)=1/(2s+1), dt=.2 -> H(z)=(1+z^-1)/(21-19z^-1).
        block = self.lag().discretize(.2, method="bilinear")
        self.close(block.a, [[[19/21]]])
        self.close(block.b, [[[2/21]]])
        self.close(block.c, [[[20/21]]])
        self.close(block.d, [[[1/21]]])
        state, output = block.advance(self.tensor([[0.]]), self.tensor([[1.]]))
        self.close(output, [[1/21]])
        _, following = block.advance(state, self.tensor([[1.]]))
        self.close(following, [[1/21+40/441]])

    def test_pid_known_parallel_terms_and_memory(self):
        pid = self.pid()
        state, output = pid.advance(self.tensor([[0., 0., 0.]]), self.tensor([[.5]]), .1)
        self.close(state, [[.5, .05, 5.]])
        self.close(output, [[21.15]])
        state, output = pid.advance(state, self.tensor([[.5]]), .1)
        self.close(state, [[.5, .1, 0.]])
        self.close(output, [[1.3]])

    def test_pid_conditional_integration_and_reversal(self):
        pid = self.pid(kp=2., ki=1., kd=0., lower=-1., upper=1.)
        state = self.tensor([[0., 0., 0.]])
        for _ in range(20):
            state, output = pid.advance(state, self.tensor([[1.]]), .1)
        self.close(state[:, 1:2], [[0.]])
        self.close(output, [[1.]])
        state, output = pid.advance(state, self.tensor([[-.25]]), .1)
        self.close(state[:, 1:2], [[-.025]])
        self.close(output, [[-.525]])

    def test_filtered_derivative_and_explicit_initial_error(self):
        pid = self.pid(kp=0., ki=0., kd=1., tau=.1)
        memory, output = pid.advance(self.tensor([[0., 0., 0.]]), self.tensor([[1.]]), .1)
        expected = 10*(1-math.exp(-1))
        self.close(output, [[expected]])
        _, following = pid.advance(memory, self.tensor([[1.]]), .1)
        self.close(following, [[expected*math.exp(-1)]])
        _, no_kick = pid.advance(self.tensor([[1., 0., 0.]]), self.tensor([[1.]]), .1)
        self.close(no_kick, [[0.]])

    def test_delay_queue_and_zero_delay_ownership(self):
        delay = DelayLine(2, 2)
        memory = self.tensor([[1., 2., 3., 4.]])
        updated, output = delay.advance(memory, self.tensor([[5., 6.]]))
        self.close(output, [[3., 4.]])
        self.close(updated, [[5., 6., 1., 2.]])
        _, output = delay.advance(updated, self.tensor([[7., 8.]]))
        self.close(output, [[1., 2.]])
        self.close(memory, [[1., 2., 3., 4.]])
        sample = self.tensor([[5., 6.]])
        _, direct = DelayLine(2, 0).advance(self.tensor([[]]), sample)
        direct.zero_()
        self.close(sample, [[5., 6.]])

    def test_deadband_hysteresis_and_nonfinite_inputs(self):
        value = self.tensor([[-2., -.5, 0., .5, 2.]])
        self.close(deadband(value, self.tensor(.5)), [[-1.5, 0., 0., 0., 1.5]])
        result = hysteresis(value, self.tensor([[1., 1., -1., -1., -1.]]), self.tensor(-1.), self.tensor(1.), self.tensor(-3.), self.tensor(4.))
        self.close(result, [[-3., 1., -1., -1., 4.]])
        self.assertTrue(bool(torch.isnan(deadband(value, self.tensor(-1.))).all()))
        memory, output = self.pid().advance(self.tensor([[0., 0., 0.]]), self.tensor([[torch.nan]]), .1)
        self.assertTrue(bool(torch.isnan(memory).all() & torch.isnan(output).all()))

    def test_float32_and_invalid_configuration(self):
        state, _ = self.lag(torch.float32).discretize(.1).advance(self.tensor([[0.]], torch.float32), self.tensor([[1.]], torch.float32))
        self.close(state, [[1-math.exp(-.05)]], atol=2e-6, rtol=2e-6)
        for interval in (0., -1., torch.inf):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                self.lag().discretize(interval)
        with self.assertRaises(ValueError):
            self.lag().discretize(.1, method="unsupported")
        with self.assertRaises(ValueError):
            self.pid(tau=-1.)
        with self.assertRaises(ValueError):
            self.pid(lower=2., upper=1.)
        with self.assertRaises(ValueError):
            DelayLine(1, -1)
