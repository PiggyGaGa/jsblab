"""TST-308: force axes, offset moments, dimensionless propeller and energy."""

import math
import torch

from jsbsim_torch.dynamics.aerodynamics import coefficient_wrench
from jsbsim_torch.dynamics.propeller import Propeller
from jsbsim_torch.math import Table1D
from support import TensorTest


class AerodynamicsTests(TensorTest):
    def test_wind_forces_and_reference_point_moments(self):
        wrench = coefficient_wrench(self.tensor([100.]), self.tensor([2.]), self.tensor([[4., 1., 4.]]),
                                    self.tensor([[.1, .2, .5]]), self.tensor([[.01, .02, .03]]),
                                    self.tensor([0.]), self.tensor([0.]), self.tensor([[1., 0., 0.]]), self.tensor([[0., 0., 0.]]))
        self.close(wrench.force_body, [[-20., 40., -100.]])
        self.close(wrench.moment_body, [[8., 104., 64.]])

    def test_rotated_lift_and_drag(self):
        wrench = coefficient_wrench(self.tensor([100.]), self.tensor([2.]), self.tensor([[4., 1., 4.]]),
                                    self.tensor([[.1, .2, .5]]), self.tensor([[0., 0., 0.]]),
                                    self.tensor([math.pi/2]), self.tensor([0.]),
                                    self.tensor([[0., 0., 0.]]), self.tensor([[0., 0., 0.]]))
        self.close(wrench.force_body, [[100., 40., -20.]])


class PropellerTests(TensorTest):
    def propeller(self, spin=1.):
        ct = Table1D(self.tensor([0., 1.]), self.tensor([.1, .1]))
        cp = Table1D(self.tensor([0., 1.]), self.tensor([.2, .2]))
        return Propeller(self.tensor([1.]), self.tensor([[1., 0., 0.]]),
                         self.tensor([[0., 1., 0.]]), self.tensor([spin]), self.tensor([.01]), ct, cp)

    def test_static_thrust_power_reaction_and_offset(self):
        prop = self.propeller()
        result = prop.evaluate(self.tensor([20*math.pi]), self.tensor([[0., 0., 0.]]), self.tensor([1.]),
                               self.tensor([[0., 0., 0.]]), self.tensor([[0., 0., 0.]]))
        self.close(result.wrench.force_body, [[10., 0., 0.]])
        self.close(result.wrench.moment_body, [[-10/math.pi, 0., -10.]])
        self.close(result.shaft_power, [200.])
        self.close(result.load_torque*self.tensor([20*math.pi]), result.shaft_power)
        self.close(result.induced_velocity, [math.sqrt(20/math.pi)])
        self.assertTrue(bool(result.valid.all()))

    def test_spin_direction_and_gyroscopic_torque(self):
        result = self.propeller(-1.).evaluate(self.tensor([20*math.pi]), self.tensor([[0., 0., 0.]]), self.tensor([1.]),
                                             self.tensor([[0., 0., 0.]]), self.tensor([[0., 1., 0.]]))
        self.close(result.wrench.moment_body, [[10/math.pi, 0., -10.-.2*math.pi]])

    def test_reverse_inflow_is_explicitly_invalid(self):
        result = self.propeller().evaluate(self.tensor([20*math.pi]), self.tensor([[-1., 0., 0.]]), self.tensor([1.]),
                                           self.tensor([[0., 0., 0.]]), self.tensor([[0., 0., 0.]]))
        self.assertFalse(bool(result.valid.any()))
        self.assertTrue(bool(torch.isnan(result.wrench.force_body).all()))
