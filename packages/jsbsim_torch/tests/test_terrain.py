"""TST-330: signed plane distances, translation, batching and ownership."""

import math

import torch
from jsbsim_torch.dynamics import PlaneSurface
from support import TensorTest


class TerrainTests(TensorTest):
    def test_flat_plane_sign_and_per_environment_height(self):
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
            self.tensor([[0.0, 0.0, -1.0]] * 2),
        )
        result = surface.sample(
            self.tensor(
                [
                    [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
                    [[0.0, 0.0, 1.0], [0.0, 0.0, 3.0]],
                ]
            ),
            self.tensor([0.0, 0.0]),
        )
        self.close(result.signed_distance, [[1.0, -1.0], [1.0, -1.0]])
        self.assertTrue(bool(result.valid.all()))

    def test_inclined_plane_uses_normal_distance_not_vertical_height(self):
        a = 1 / math.sqrt(2)
        surface = PlaneSurface(
            self.tensor([[1.0, 0.0, 0.0]]), self.tensor([[a, 0.0, -a]])
        )
        result = surface.sample(
            self.tensor([[[2.0, 3.0, 0.0], [1.0, 0.0, 1.0]]]), self.tensor([0.0])
        )
        self.close(result.signed_distance, [[a, -a]])

    def test_translation_and_material_velocity_at_independent_times(self):
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0]] * 2),
            self.tensor([[0.0, 0.0, -1.0]] * 2),
            self.tensor([[3.0, 0.0, -2.0]] * 2),
        )
        result = surface.sample(
            self.tensor([[[0.0, 0.0, -3.0]]] * 2), self.tensor([1.0, 2.0])
        )
        self.close(result.signed_distance, [[1.0], [-1.0]])
        self.close(result.velocity_ned, [[[3.0, 0.0, -2.0]]] * 2)

    def test_copied_configuration_owned_results_and_pure_queries(self):
        point, normal, velocity = (
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, -1.0]]),
            self.tensor([[1.0, 0.0, 0.0]]),
        )
        surface = PlaneSurface(point, normal, velocity)
        point.fill_(99.0)
        normal.zero_()
        velocity.zero_()
        position, time = self.tensor([[[0.0, 0.0, -0.5]]]), self.tensor([1.0])
        result = surface.sample(position, time)
        result.normal_ned.zero_()
        result.velocity_ned.zero_()
        result.signed_distance.zero_()
        again = surface.sample(position, time)
        self.close(again.signed_distance, [[0.5]])
        self.close(again.normal_ned, [[[0.0, 0.0, -1.0]]])
        self.close(again.velocity_ned, [[[1.0, 0.0, 0.0]]])
        self.close(position, [[[0.0, 0.0, -0.5]]])
        self.close(time, [1.0])

    def test_nonfinite_queries_are_local_and_never_valid(self):
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0]] * 2), self.tensor([[0.0, 0.0, -1.0]] * 2)
        )
        result = surface.sample(
            self.tensor(
                [
                    [[0.0, 0.0, -1.0], [torch.nan, 0.0, 0.0]],
                    [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]],
                ]
            ),
            self.tensor([0.0, torch.inf]),
        )
        self.close(result.valid, [[True, False], [False, False]], atol=0, rtol=0)
        self.assertTrue(bool(torch.isnan(result.signed_distance[1]).all()))
        self.assertTrue(bool(torch.isnan(result.normal_ned[0, 1]).all()))

    def test_float32_and_invalid_geometry_metadata(self):
        for dtype in (torch.float32, torch.float64):
            surface = PlaneSurface(
                self.tensor([[0.0, 0.0, 0.0]], dtype),
                self.tensor([[0.0, 0.0, -1.0]], dtype),
            )
            result = surface.sample(
                self.tensor([[[0.0, 0.0, -0.5]]], dtype), self.tensor([0.0], dtype)
            )
            self.close(result.signed_distance, [[0.5]], atol=1e-6)
            self.assertEqual(result.signed_distance.dtype, dtype)
        for normal in ([[0.0, 0.0, 0.0]], [[0.0, 0.0, -2.0]], [[0.0, torch.nan, -1.0]]):
            with self.assertRaises(ValueError):
                PlaneSurface(self.tensor([[0.0, 0.0, 0.0]]), self.tensor(normal))
        with self.assertRaises(ValueError):
            surface.sample(self.tensor([[0.0, 0.0, 0.0]]), self.tensor([0.0]))
        with self.assertRaises(ValueError):
            surface.sample(self.tensor([[[0.0, 0.0, 0.0]]]), self.tensor([[0.0]]))
