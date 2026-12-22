"""TST-308: force axes, offset moments, dimensionless propeller and energy."""

import math

import torch
from jsbsim_torch.dynamics.aerodynamics import coefficient_wrench
from jsbsim_torch.dynamics.propeller import Propeller
from jsbsim_torch.math import Table1D
from support import TensorTest


class AerodynamicsTests(TensorTest):
    def test_wind_forces_and_reference_point_moments(self):
        wrench = coefficient_wrench(
            self.tensor([100.0]),
            self.tensor([2.0]),
            self.tensor([[4.0, 1.0, 4.0]]),
            self.tensor([[0.1, 0.2, 0.5]]),
            self.tensor([[0.01, 0.02, 0.03]]),
            self.tensor([0.0]),
            self.tensor([0.0]),
            self.tensor([[1.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
        )
        self.close(wrench.force_body, [[-20.0, 40.0, -100.0]])
        self.close(wrench.moment_body, [[8.0, 104.0, 64.0]])

    def test_rotated_lift_and_drag(self):
        wrench = coefficient_wrench(
            self.tensor([100.0]),
            self.tensor([2.0]),
            self.tensor([[4.0, 1.0, 4.0]]),
            self.tensor([[0.1, 0.2, 0.5]]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([math.pi / 2]),
            self.tensor([0.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
        )
        self.close(wrench.force_body, [[100.0, 40.0, -20.0]])


class PropellerTests(TensorTest):
    def propeller(self, spin=1.0):
        ct = Table1D(self.tensor([0.0, 1.0]), self.tensor([0.1, 0.1]))
        cp = Table1D(self.tensor([0.0, 1.0]), self.tensor([0.2, 0.2]))
        return Propeller(
            self.tensor([1.0]),
            self.tensor([[1.0, 0.0, 0.0]]),
            self.tensor([[0.0, 1.0, 0.0]]),
            self.tensor([spin]),
            self.tensor([0.01]),
            ct,
            cp,
        )

    def test_static_thrust_power_reaction_and_offset(self):
        prop = self.propeller()
        result = prop.evaluate(
            self.tensor([20 * math.pi]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([1.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
        )
        self.close(result.wrench.force_body, [[10.0, 0.0, 0.0]])
        self.close(result.wrench.moment_body, [[-10 / math.pi, 0.0, -10.0]])
        self.close(result.shaft_power, [200.0])
        self.close(result.load_torque * self.tensor([20 * math.pi]), result.shaft_power)
        self.close(result.induced_velocity, [math.sqrt(20 / math.pi)])
        self.assertTrue(bool(result.valid.all()))

    def test_spin_direction_and_gyroscopic_torque(self):
        result = self.propeller(-1.0).evaluate(
            self.tensor([20 * math.pi]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([1.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 1.0, 0.0]]),
        )
        self.close(
            result.wrench.moment_body, [[10 / math.pi, 0.0, -10.0 - 0.2 * math.pi]]
        )

    def test_mach_curves_match_separate_lookups_on_different_grids(self):
        """PRF-003, TST-433. Either Mach curve can be absent."""
        for dtype in (torch.float32, torch.float64):

            def curve(rows, values, dtype=dtype):
                return Table1D(self.tensor(rows, dtype), self.tensor(values, dtype))

            ct = curve([0, 1, 3], [0.12, 0.08, 0.02])
            cp = curve([0, 2], [0.2, 0.1])
            thrust = curve([0.7, 1.0], [1, 0.6])
            power = curve([0.1, 0.8, 1.2], [1, 1.1, 1.5])
            omega = self.tensor([100, 200, 300, 150], dtype)
            sound = self.tensor([150, 120, 85, 110], dtype)
            axial = self.tensor([0, 10, 65, 12], dtype)
            zeros = torch.zeros_like(axial)
            velocity = torch.stack((axial, zeros, zeros), -1)
            ones = torch.ones_like(omega)
            axis = torch.stack((ones, zeros, zeros), -1)
            origin = torch.zeros_like(axis)
            turns = omega / (2 * math.pi)
            j = axial / turns
            mach = torch.hypot(0.5 * omega, axial) / sound
            for tm, pm in (
                (None, None),
                (thrust, None),
                (None, power),
                (thrust, power),
            ):
                prop = Propeller(
                    ones,
                    axis,
                    origin,
                    ones,
                    ones,
                    ct,
                    cp,
                    thrust_mach=tm,
                    power_mach=pm,
                )
                result = prop.evaluate(
                    omega, velocity, ones, origin, origin, speed_of_sound=sound
                )
                expected_ct = ct(j) * (tm(mach) if tm is not None else ones)
                expected_cp = cp(j) * (pm(mach) if pm is not None else ones)
                torch.testing.assert_close(
                    result.wrench.force_body[:, 0], turns.square() * expected_ct
                )
                torch.testing.assert_close(
                    result.load_torque, turns.square() * expected_cp / (2 * math.pi)
                )
                invalid = velocity.clone()
                invalid[-1, 1] = torch.inf
                bad = prop.evaluate(
                    omega, invalid, ones, origin, origin, speed_of_sound=sound
                )
                self.close(bad.valid, [True, True, True, False], atol=0, rtol=0)
                self.assertTrue(bool(torch.isnan(bad.shaft_power[-1])))

    def test_reverse_inflow_is_explicitly_invalid(self):
        result = self.propeller().evaluate(
            self.tensor([20 * math.pi]),
            self.tensor([[-1.0, 0.0, 0.0]]),
            self.tensor([1.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
        )
        self.assertFalse(bool(result.valid.any()))
        self.assertTrue(bool(torch.isnan(result.wrench.force_body).all()))
