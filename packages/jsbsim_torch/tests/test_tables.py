"""TST-303: affine/bilinear identities, clamped boundaries and singleton axes."""

import torch
from jsbsim_torch.math import Table1D, Table2D
from support import TensorTest


class TableTests(TensorTest):
    def test_linear_nodes_interior_and_clamp(self):
        table = Table1D(self.tensor([0.0, 1.0, 3.0]), self.tensor([1.0, 3.0, 7.0]))
        self.close(
            table(self.tensor([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0])),
            [1.0, 1.0, 2.0, 3.0, 5.0, 7.0, 7.0],
        )
        self.assertTrue(
            bool(torch.isnan(table(self.tensor([torch.nan, torch.inf]))).all())
        )

    def test_bilinear_cross_term_and_broadcast(self):
        # f(x,y) = 1 + 2x + 3y + xy, sampled on a nonuniform grid.
        table = Table2D(
            self.tensor([0.0, 2.0]),
            self.tensor([0.0, 3.0]),
            self.tensor([[1.0, 10.0], [5.0, 20.0]]),
        )
        self.close(table(self.tensor([1.0, 2.0]), self.tensor([1.5])), [9.0, 12.5])
        self.close(
            table(self.tensor([-1.0, 4.0]), self.tensor([4.0, -1.0])), [10.0, 5.0]
        )

    def test_singleton_axes_and_float32(self):
        t = Table2D(
            self.tensor([2.0]), self.tensor([0.0, 4.0]), self.tensor([[3.0, 7.0]])
        )
        self.close(t(self.tensor([-100.0, 100.0]), self.tensor([2.0, 4.0])), [5.0, 7.0])
        constant = Table1D(
            self.tensor([0.0], torch.float32), self.tensor([8.0], torch.float32)
        )
        self.close(constant(self.tensor([-3.0, 10.0], torch.float32)), [8.0, 8.0])

    def test_rejects_bad_grid_values_and_dtype(self):
        for rows in ([1.0, 1.0], [2.0, 1.0], [0.0, torch.nan]):
            with self.assertRaises(ValueError):
                Table1D(self.tensor(rows), self.tensor([1.0, 2.0]))
        with self.assertRaises(ValueError):
            Table2D(
                self.tensor([0.0, 1.0]),
                self.tensor([0.0, 1.0]),
                self.tensor([[1.0, 2.0]]),
            )
        with self.assertRaises(ValueError):
            Table1D(self.tensor([0.0]), self.tensor([1.0]))(
                self.tensor([0.0], torch.float32)
            )

    def test_query_gradient_inside_cell(self):
        query = self.tensor([0.4]).requires_grad_()
        value = Table1D(self.tensor([0.0, 1.0]), self.tensor([1.0, 4.0]))(query)
        value.sum().backward()
        self.close(query.grad, [3.0])
