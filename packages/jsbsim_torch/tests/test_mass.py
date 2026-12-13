"""TST-304: displaced forces, component CG, full inertia and invalid bodies."""

import torch
from jsbsim_torch import FlightState, MassProperties, ModelOutput, Wrench
from jsbsim_torch.dynamics.rigid_body import derivative
from support import TensorTest


class MassTests(TensorTest):
    def test_parallel_axis_and_off_diagonal_terms(self):
        masses = self.tensor([[1.0, 1.0]])
        points = self.tensor([[[1.0, 2.0, 0.0], [-1.0, -2.0, 0.0]]])
        inertias = (
            torch.eye(3, device=self.device, dtype=masses.dtype).expand(1, 2, 3, 3)
            * 0.5
        )
        props = MassProperties.from_components(masses, points, inertias)
        self.close(props.mass, [2.0])
        self.close(props.cg_body, [[0.0, 0.0, 0.0]])
        self.close(
            props.inertia, [[[9.0, -4.0, 0.0], [-4.0, 3.0, 0.0], [0.0, 0.0, 11.0]]]
        )

    def test_unequal_mass_cg_and_zero_mass_component(self):
        masses = self.tensor([[1.0, 3.0, 0.0]])
        points = self.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [50.0, 50.0, 50.0]]])
        inertias = torch.zeros((1, 3, 3, 3), device=self.device, dtype=masses.dtype)
        inertias[:, :2] = torch.eye(3, device=self.device, dtype=masses.dtype)
        props = MassProperties.from_components(masses, points, inertias)
        self.close(props.cg_body, [[1.5, 0.0, 0.0]])
        self.close(props.inertia, [[[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]])

    def test_off_center_force_and_nondiagonal_acceleration(self):
        wrench = Wrench.at_point(
            self.tensor([[0.0, 0.0, 2.0]]),
            self.tensor([[1.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
        )
        self.close(wrench.moment_body, [[0.0, -2.0, 0.0]])
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        props = MassProperties(
            self.tensor([2.0]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[[2.0, 0.5, 0.0], [0.5, 3.0, 0.0], [0.0, 0.0, 4.0]]]),
        )
        output = ModelOutput(
            Wrench(self.tensor([[4.0, 0.0, 0.0]]), self.tensor([[2.0, 0.5, 0.0]])),
            state.systems.clone(),
        )
        d = derivative(state, props, output, self.tensor([[0.0, 0.0, 0.0]]))
        self.close(d[:, 3:6], [[2.0, 0.0, 0.0]])
        self.close(d[:, 10:13], [[1.0, 0.0, 0.0]])

    def test_invalid_mass_and_inertia(self):
        for mass, diagonal in (
            (0.0, [1.0, 1.0, 1.0]),
            (1.0, [0.0, 1.0, 1.0]),
            (1.0, [1.0, 1.0, 3.0]),
        ):
            with self.assertRaises(ValueError):
                MassProperties(
                    self.tensor([mass]),
                    self.tensor([[0.0, 0.0, 0.0]]),
                    torch.diag_embed(self.tensor([diagonal])),
                )
        with self.assertRaises(ValueError):
            MassProperties(
                self.tensor([1.0]),
                self.tensor([[0.0, 0.0, 0.0]]),
                self.tensor([[[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]),
            )

    def test_zero_mass_with_intrinsic_inertia_is_rejected(self):
        masses = self.tensor([[1.0, 0.0]])
        points = torch.zeros((1, 2, 3), device=self.device, dtype=masses.dtype)
        inertias = torch.eye(3, device=self.device, dtype=masses.dtype).expand(
            1, 2, 3, 3
        )
        with self.assertRaises(ValueError):
            MassProperties.from_components(masses, points, inertias)

    def test_small_inertia_asymmetry_uses_relative_scale(self):
        matrix = self.tensor(
            [[[1e-6, 1e-7, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]]], torch.float32
        )
        with self.assertRaises(ValueError):
            MassProperties(
                self.tensor([1.0], torch.float32),
                self.tensor([[0.0, 0.0, 0.0]], torch.float32),
                matrix,
            )
