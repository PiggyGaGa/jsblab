"""TST-302: independently known axes, composition, wind frames and degeneracy."""

import math

import torch
from jsbsim_torch.math import rotation as rot
from support import TensorTest


class RotationTests(TensorTest):
    def test_known_right_hand_rotations(self):
        angles = self.tensor(
            [[0.0, 0.0, math.pi / 2], [0.0, math.pi / 2, 0.0], [math.pi / 2, 0.0, 0.0]]
        )
        vectors = self.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.close(
            rot.rotate(rot.from_euler(angles), vectors),
            [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
        )

    def test_composition_and_inverse(self):
        a = rot.from_euler(self.tensor([[0.3, -0.2, 0.7]]))
        b = rot.from_euler(self.tensor([[-0.5, 0.1, -0.4]]))
        vector = self.tensor([[2.0, -3.0, 5.0]])
        self.close(
            rot.rotate(rot.multiply(a, b), vector), rot.rotate(a, rot.rotate(b, vector))
        )
        self.close(rot.inverse_rotate(a, rot.rotate(a, vector)), vector)
        self.close(rot.to_euler(a), [[0.3, -0.2, 0.7]])
        matrix = rot.to_matrix(a)
        self.close(
            matrix @ matrix.transpose(-1, -2),
            torch.eye(3, device=self.device, dtype=a.dtype)[None],
        )
        self.close(torch.linalg.det(matrix), [1.0])

    def test_sign_equivalence_and_invalid_norm(self):
        q = rot.from_euler(self.tensor([[0.1, 0.2, 0.3]]))
        self.close(rot.to_matrix(q), rot.to_matrix(-q))
        self.close(rot.normalize_quaternion(3 * q), q)
        # PRF-004, TST-433. Check the grouped entries against the original
        # scalar formulas, including non-unit inputs and leading dimensions.
        for dtype in (torch.float32, torch.float64):
            raw = self.tensor([[[1, -3, 2, 0.5], [0.1, 1, 0.4, -0.7]]], dtype)
            w, x, y, z = rot.normalize_quaternion(raw).unbind(-1)
            expected = torch.stack(
                (
                    1 - 2 * (y * y + z * z),
                    2 * (x * y - w * z),
                    2 * (x * z + w * y),
                    2 * (x * y + w * z),
                    1 - 2 * (x * x + z * z),
                    2 * (y * z - w * x),
                    2 * (x * z - w * y),
                    2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y),
                ),
                -1,
            ).reshape(1, 2, 3, 3)
            self.close(rot.to_matrix(raw), expected, atol=0, rtol=0)
        self.assertTrue(
            bool(
                torch.isnan(
                    rot.normalize_quaternion(self.tensor([[0.0, 0.0, 0.0, 0.0]]))
                ).all()
            )
        )

    def test_wind_axis_points_along_relative_velocity(self):
        alpha, beta = self.tensor([0.2]), self.tensor([-0.3])
        expected = self.tensor(
            [
                [
                    math.cos(0.2) * math.cos(0.3),
                    -math.sin(0.3),
                    math.sin(0.2) * math.cos(0.3),
                ]
            ]
        )
        self.close(rot.wind_to_body(alpha, beta)[:, :, 0], expected)
        self.close(
            rot.structural_to_body(self.tensor([[2.0, 3.0, 4.0]])), [[-2.0, 3.0, -4.0]]
        )
