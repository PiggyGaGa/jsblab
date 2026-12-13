"""TST-317: arbitrary point loads, CG transfer and fixed-axis force mappings."""

import torch
from jsbsim_torch.dynamics import ThrustArray, sum_point_forces
from support import TensorTest


class EffectorTests(TensorTest):
    def geometry(self):
        axes = self.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
        points = self.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]])
        return axes, points

    def test_point_force_and_free_moment_superposition(self):
        _, points = self.geometry()
        force = self.tensor([[[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]]])
        free = self.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -3.0]]])
        result = sum_point_forces(force, points, self.tensor([[0.0, 0.0, 0.0]]), free)
        self.close(result.force_body, [[2.0, 0.0, 3.0]])
        self.close(result.moment_body, [[1.0, -3.0, -5.0]])
        force.zero_()
        self.close(result.force_body, [[2.0, 0.0, 3.0]])

    def test_cg_shift_changes_only_the_reference_moment(self):
        _, points = self.geometry()
        force = self.tensor([[[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]]])
        free = self.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -3.0]]])
        shifted = sum_point_forces(
            force, points, self.tensor([[0.5, 0.0, -0.25]]), free
        )
        self.close(shifted.force_body, [[2.0, 0.0, 3.0]])
        self.close(shifted.moment_body, [[1.0, -1.0, -5.0]])

    def test_force_couple_is_independent_of_moment_reference(self):
        forces = self.tensor([[[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]])
        points = self.tensor([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
        for cg in ([[0.0, 0.0, 0.0]], [[3.0, 4.0, 5.0]]):
            with self.subTest(cg=cg):
                result = sum_point_forces(forces, points, self.tensor(cg))
                self.close(result.force_body, [[0.0, 0.0, 0.0]])
                self.close(result.moment_body, [[0.0, 0.0, -4.0]])

    def test_arbitrary_unit_axis_for_both_precisions(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                bank = ThrustArray(
                    self.tensor([[[1 / 3, 2 / 3, 2 / 3]]], dtype),
                    self.tensor([[[0.0, 0.0, 1.0]]], dtype),
                )
                result = bank.evaluate(
                    self.tensor([[3.0]], dtype),
                    self.tensor([[0.0, 0.0, 0.0]], dtype),
                    self.tensor([[3.0]], dtype),
                )
                tolerance = 2e-6 if dtype == torch.float32 else 1e-10
                self.close(
                    result.force_body, [[1.0, 2.0, 2.0]], atol=tolerance, rtol=tolerance
                )
                self.close(
                    result.moment_body,
                    [[-1.0, 3.0, 2.0]],
                    atol=tolerance,
                    rtol=tolerance,
                )

    def test_signed_forces_do_not_infer_a_motor_reaction(self):
        axes, points = self.geometry()
        bank = ThrustArray(axes, points)
        result = bank.evaluate(
            self.tensor([[-2.0, 0.0]]), self.tensor([[0.0, 0.0, 0.0]])
        )
        self.close(result.force_body, [[-2.0, 0.0, 0.0]])
        self.close(result.moment_body, [[0.0, 0.0, 2.0]])

    def test_allocation_matrix_has_physical_axes_and_known_coefficients(self):
        axes, points = self.geometry()
        bank = ThrustArray(axes, points)
        cg, gain, thrust = (
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.5, -1.0]]),
            self.tensor([[2.0, 3.0]]),
        )
        matrix = bank.allocation_matrix(cg, gain)
        self.close(
            matrix,
            [
                [
                    [1.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 1.0],
                    [0.5, 0.0],
                    [0.0, -1.0],
                    [-1.0, -1.0],
                ]
            ],
        )
        mapped = (matrix @ thrust.unsqueeze(-1)).squeeze(-1)
        self.close(mapped, [[2.0, 0.0, 3.0, 1.0, -3.0, -5.0]])
        direct = bank.evaluate(thrust, cg, gain * thrust)
        self.close(torch.cat((direct.force_body, direct.moment_body), -1), mapped)

    def test_per_environment_geometry_and_forces_are_independent(self):
        axes = self.tensor(
            [[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]]
        )
        points = self.tensor(
            [[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]
        )
        bank = ThrustArray(axes, points)
        result = bank.evaluate(
            self.tensor([[2.0, 3.0]] * 2),
            self.tensor([[0.0, 0.0, 0.0]] * 2),
            self.tensor([[1.0, -3.0]] * 2),
        )
        self.close(result.force_body, [[2.0, 0.0, 3.0], [-3.0, 2.0, 0.0]])
        self.close(result.moment_body, [[1.0, -3.0, -5.0], [1.0, 1.0, 3.0]])

    def test_geometry_is_owned_and_not_affected_by_input_mutation(self):
        axes, points = self.geometry()
        bank = ThrustArray(axes, points)
        axes.zero_()
        points.fill_(999.0)
        result = bank.evaluate(
            self.tensor([[2.0, 3.0]]), self.tensor([[0.0, 0.0, 0.0]])
        )
        self.close(result.force_body, [[2.0, 0.0, 3.0]])
        self.close(result.moment_body, [[0.0, -3.0, -2.0]])

    def test_invalid_geometry_shapes_and_dtypes_are_rejected(self):
        axes, points = self.geometry()
        for bad in (torch.zeros_like(axes), 2 * axes, torch.full_like(axes, torch.nan)):
            with self.subTest(axes=bad), self.assertRaises(ValueError):
                ThrustArray(bad, points)
        with self.assertRaises(ValueError):
            ThrustArray(axes, torch.full_like(points, torch.inf))
        with self.assertRaises(TypeError):
            ThrustArray(axes.to(torch.long), points.to(torch.long))
        bank = ThrustArray(axes, points)
        with self.assertRaises(ValueError):
            bank.evaluate(self.tensor([[1.0]]), self.tensor([[0.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            bank.allocation_matrix(
                self.tensor([[0.0, 0.0, 0.0]]), self.tensor([[1.0, 2.0]], torch.float32)
            )

    def test_nonfinite_load_propagates_only_within_its_environment(self):
        _, points = self.geometry()
        force = self.tensor(
            [
                [[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
                [[torch.nan, 0.0, 0.0], [0.0, 0.0, 3.0]],
            ]
        )
        result = sum_point_forces(
            force, points.expand(2, 2, 3), self.tensor([[0.0, 0.0, 0.0]] * 2)
        )
        self.close(result.force_body[:1], [[2.0, 0.0, 3.0]])
        self.close(result.moment_body[:1], [[0.0, -3.0, -2.0]])
        self.assertTrue(bool(torch.isnan(result.force_body[1]).any()))
        self.assertTrue(bool(torch.isnan(result.moment_body[1]).any()))
