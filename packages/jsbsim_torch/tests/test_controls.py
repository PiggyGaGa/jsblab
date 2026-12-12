"""TST-307: asymmetric scales, actuator ODE, detent traversal and reset purity."""

import torch

from jsbsim_torch.dynamics.controls import AerosurfaceScale, KinematicActuator, first_order_derivative
from support import TensorTest


class ControlTests(TensorTest):
    def test_asymmetric_scale_and_explicit_saturation(self):
        scale = AerosurfaceScale(output_min=-20., output_max=15.)
        command = self.tensor([-2., -1., 0., .5, 2.])
        self.close(scale(command), [-40., -20., 0., 7.5, 30.])
        self.close(scale(command.clamp(-1, 1)), [-20., -20., 0., 7.5, 15.])
        linear = AerosurfaceScale(input_min=0., input_max=1., output_min=2., output_max=6., zero_centered=False)
        self.close(linear(self.tensor([0., .5, 1.])), [2., 4., 6.])

    def test_rate_limit_and_invalid_time_constant(self):
        position, command = self.tensor([0., .2, 0.]), self.tensor([2., .4, 1.])
        result = first_order_derivative(position, command, self.tensor([.5, .5, 0.]),
                                        self.tensor([-1.]*3), self.tensor([1.]*3), self.tensor([1.]*3))
        self.close(result[:2], [1., .4])
        self.assertTrue(bool(torch.isnan(result[2])))

    def test_mixed_detents_both_directions_and_multiple_boundaries(self):
        actuator = KinematicActuator(self.tensor([0., 10., 20., 30.]), self.tensor([0., 2., 1., 1.]))
        position = self.tensor([0., 30., 5., 25.])
        target = self.tensor([30., 0., 5., 0.])
        self.close(actuator.advance(position, target, 2.5), [15., 7.5, 5., 5.])
        self.close(position, [0., 30., 5., 25.])
        self.close(actuator.advance(position, target, 0.), position)
        self.close(actuator.advance(position, target, 10.), target)

    def test_rejects_unsupported_instantaneous_segments(self):
        with self.assertRaises(ValueError):
            KinematicActuator(self.tensor([0., 10., 20.]), self.tensor([0., 0., 1.]))
        with self.assertRaises(ValueError):
            AerosurfaceScale(input_min=0., input_max=1.)
