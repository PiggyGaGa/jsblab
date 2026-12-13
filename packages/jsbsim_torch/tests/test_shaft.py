"""TST-323: carrier inertia, reaction torque and coupled momentum/energy."""

import math

import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig
from jsbsim_torch.dynamics import (
    DynamicPropeller,
    TorqueSpeedDrive,
    carrier_mass_properties,
)
from jsbsim_torch.dynamics.propeller import Propeller
from jsbsim_torch.math import Table1D
from jsbsim_torch.sim import ComponentOutput, CompositeDynamics, ContinuousComponent
from support import TensorTest


class ShaftTests(TensorTest):
    def rotor(
        self,
        axes=None,
        spin=None,
        *,
        ct=0.0,
        cp=0.0,
        location=None,
        dtype=torch.float64,
    ):
        axes = [[1.0, 0.0, 0.0]] if axes is None else axes
        n = len(axes)
        return DynamicPropeller(
            Propeller(
                self.tensor([1.0] * n, dtype),
                self.tensor(axes, dtype),
                self.tensor(location or [[0.0, 0.0, 0.0]] * n, dtype),
                self.tensor(spin or [1.0] * n, dtype),
                self.tensor([1.0] * n, dtype),
                Table1D(self.tensor([0.0], dtype), self.tensor([ct], dtype)),
                Table1D(self.tensor([0.0], dtype), self.tensor([cp], dtype)),
            )
        )

    def evaluate(self, rotor, speed, drive, body_rate=None):
        p = rotor.propeller
        zeros = torch.zeros_like(p.axis)
        return rotor.evaluate(
            speed,
            drive,
            zeros,
            torch.ones_like(p.diameter),
            zeros,
            zeros if body_rate is None else body_rate,
        )

    def test_drive_envelope_limits_ownership_and_invalid_values(self):
        stall = self.tensor([10.0] * 4)
        drive = TorqueSpeedDrive(stall, self.tensor([100.0] * 4))
        stall.zero_()
        self.close(
            drive(
                self.tensor([0.0, 0.5, 1.0, 2.0]), self.tensor([0.0, 0.0, 50.0, 100.0])
            ),
            [0.0, 5.0, 5.0, 0.0],
        )
        self.assertTrue(
            bool(
                torch.isnan(
                    drive(
                        self.tensor([1.0, torch.inf, 0.0, 1.0]),
                        self.tensor([-1.0, 0.0, 0.0, 0.0]),
                    )[:2]
                ).all()
            )
        )
        with self.assertRaises(ValueError):
            TorqueSpeedDrive(self.tensor([-1.0]), self.tensor([100.0]))
        with self.assertRaises(ValueError):
            TorqueSpeedDrive(self.tensor([1.0]), self.tensor([0.0]))

    def test_known_thrust_load_and_reaction_are_not_double_counted(self):
        rotor = self.rotor(ct=0.25, cp=2 * math.pi, location=[[0.0, 1.0, 0.0]])
        result = self.evaluate(rotor, self.tensor([2 * math.pi]), self.tensor([3.0]))
        self.close(result.wrench.force_body, [[0.25, 0.0, 0.0]])
        self.close(result.load_torque, [1.0])
        self.close(result.absolute_speed_dot, [2.0])
        self.close(result.wrench.moment_body, [[-3.0, 0.0, -0.25]])
        self.close(result.drive_power, [6 * math.pi])
        self.close(result.aerodynamic_power, [2 * math.pi])

    def test_gyroscopic_cross_product_has_known_right_hand_sign(self):
        result = self.evaluate(
            self.rotor(),
            self.tensor([10.0]),
            self.tensor([0.0]),
            self.tensor([[0.0, 2.0, 0.0]]),
        )
        self.close(result.wrench.moment_body, [[0.0, 0.0, 20.0]])
        self.close(result.absolute_speed_dot, [0.0])

    def test_carrier_conversion_arbitrary_axes_and_original_ownership(self):
        rotor = self.rotor(axes=[[1.0, 0.0, 0.0], [1 / 3, 2 / 3, 2 / 3]])
        axes = rotor.propeller.axis
        carrier = 2 * torch.eye(3, device=self.device, dtype=torch.float64).expand(
            2, 3, 3
        )
        locked = MassProperties(
            self.tensor([1.0, 1.0]),
            self.tensor([[0.0, 0.0, 0.0]] * 2),
            carrier + axes[:, :, None] * axes[:, None, :],
        )
        before = locked.inertia.clone()
        converted = carrier_mass_properties(locked, [rotor])
        self.close(converted.inertia, carrier)
        self.close(locked.inertia, before, atol=0, rtol=0)
        self.close(converted.mass, [1.0, 1.0])

    def test_coupled_arbitrary_axis_spin_up_conserves_momentum_and_work(self):
        axes = self.tensor([[1.0, 0.0, 0.0], [1 / 3, 2 / 3, 2 / 3], [0.0, 0.0, 1.0]])
        spin = self.tensor([1.0, -1.0, 1.0])
        rotor = self.rotor(axes=axes.tolist(), spin=spin.tolist())
        torque = self.tensor([2.0] * 3)

        def evaluate(context):
            result = self.evaluate(
                rotor, context.local_state[:, 0], torque, context.state.omega_body
            )
            return ComponentOutput(result.absolute_speed_dot[:, None], result.wrench)

        model = CompositeDynamics(
            [ContinuousComponent("shaft", 1, evaluate)],
            model_id="synthetic-carrier-spin-v1",
        )
        initial = model.layout.new_state(3, device=self.device, dtype=torch.float64)
        props = MassProperties(
            self.tensor([1.0] * 3),
            torch.zeros_like(initial.position_ned),
            2 * torch.eye(3, device=self.device, dtype=torch.float64).expand(3, 3, 3),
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
            sim.step()
        state = sim.read_state()
        speed = model.layout.view(state.systems, "shaft")[:, 0]
        self.close(speed, 2 * spin, atol=2e-9)
        self.close(state.omega_body, -spin[:, None] * axes, atol=2e-9)
        self.close(rotor.relative_speed(speed, state.omega_body), [3.0] * 3, atol=2e-9)
        # H = I_carrier*w + J*nu*a = 0; E = .5*I*w²+.5*J*nu² = 3 J.
        self.close(
            2 * state.omega_body + speed[:, None] * axes,
            [[0.0, 0.0, 0.0]] * 3,
            atol=2e-9,
        )
        energy = state.omega_body.square().sum(-1) + 0.5 * speed.square()
        self.close(energy, [3.0] * 3, atol=2e-9)
        self.close(sim.fault_codes, [0] * 3, atol=0, rtol=0)

    def test_opposite_rotors_cancel_body_reaction_in_integrated_model(self):
        rotors = [self.rotor(spin=[1.0]), self.rotor(spin=[-1.0])]
        torque = self.tensor([2.0])

        def component(index):
            rotor = rotors[index]

            def evaluate(context):
                result = self.evaluate(
                    rotor, context.local_state[:, 0], torque, context.state.omega_body
                )
                return ComponentOutput(
                    result.absolute_speed_dot[:, None], result.wrench
                )

            return ContinuousComponent(f"shaft{index}", 1, evaluate)

        model = CompositeDynamics(
            [component(0), component(1)], model_id="synthetic-opposed-shafts-v1"
        )
        initial = model.layout.new_state(1, device=self.device, dtype=torch.float64)
        props = MassProperties(
            self.tensor([1.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            2 * torch.eye(3, device=self.device, dtype=torch.float64)[None],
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
            sim.step()
        self.close(sim.read_state().omega_body, [[0.0, 0.0, 0.0]], atol=2e-9)
        self.close(sim.read_state().systems, [[2.0, -2.0]], atol=2e-9)
        self.close(0.5 * sim.read_state().systems.square().sum(-1), [4.0], atol=2e-9)

    def test_invalid_rotation_and_misshaped_inputs_are_explicit(self):
        rotor = self.rotor(axes=[[1.0, 0.0, 0.0]] * 2)
        result = self.evaluate(rotor, self.tensor([1.0, -1.0]), self.tensor([0.0, 0.0]))
        self.close(result.valid, [True, False], atol=0, rtol=0)
        self.assertTrue(bool(torch.isnan(result.wrench.force_body[1]).all()))
        with self.assertRaises(ValueError):
            self.evaluate(rotor, self.tensor([1.0, 1.0]), self.tensor([[0.0, 0.0]]))

    def test_float32_absolute_relative_conversion_and_load(self):
        rotor = self.rotor(ct=0.25, cp=2 * math.pi, dtype=torch.float32)
        rate = self.tensor([[1.0, 2.0, 0.0]], torch.float32)
        absolute = rotor.absolute_speed(self.tensor([2 * math.pi], torch.float32), rate)
        self.close(
            rotor.relative_speed(absolute, rate), [2 * math.pi], atol=3e-6, rtol=3e-6
        )
        result = self.evaluate(
            rotor,
            self.tensor([2 * math.pi], torch.float32),
            self.tensor([3.0], torch.float32),
        )
        self.close(result.absolute_speed_dot, [2.0], atol=3e-6, rtol=3e-6)
        self.close(result.wrench.moment_body, [[-3.0, 0.0, 0.0]], atol=3e-6, rtol=3e-6)
