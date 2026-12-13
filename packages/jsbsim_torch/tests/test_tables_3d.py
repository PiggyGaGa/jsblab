"""TST-318: layered 3D tables, analytic values/gradients and ragged grids."""

import torch
from jsbsim_torch.math import Table2D, Table3D
from support import TensorTest


class Table3DTests(TensorTest):
    @staticmethod
    def polynomial(x, y, z):
        return (
            1
            + 2 * x
            + 3 * y
            + 4 * z
            + 5 * x * y
            + 6 * x * z
            + 7 * y * z
            + 8 * x * y * z
        )

    def regular(self, dtype=torch.float64):
        rows = self.tensor([-1.0, 0.5, 3.0], dtype)
        columns = self.tensor([-2.0, 1.0, 4.0], dtype)
        tables = self.tensor([0.0, 2.0, 5.0], dtype)
        slices = [
            Table2D(rows, columns, self.polynomial(rows[:, None], columns[None, :], z))
            for z in tables
        ]
        return Table3D(tables, slices)

    def test_nonuniform_grid_nodes_and_trilinear_cross_terms(self):
        table = self.regular()
        x, y, z = (
            self.tensor([-1.0, 0.5, 3.0, 0.2, 2.0]),
            self.tensor([-2.0, 1.0, 4.0, 0.3, 2.0]),
            self.tensor([0.0, 2.0, 5.0, 1.0, 3.0]),
        )
        self.close(table(x, y, z), self.polynomial(x, y, z))

    def test_independent_endpoint_clamping_on_all_axes(self):
        table = self.regular()
        x, y, z = (
            self.tensor([-100.0, 100.0, 1.0, 1.0]),
            self.tensor([100.0, -100.0, 2.0, 2.0]),
            self.tensor([1.0, 3.0, -100.0, 100.0]),
        )
        self.close(
            table(x, y, z),
            self.polynomial(x.clamp(-1, 3), y.clamp(-2, 4), z.clamp(0, 5)),
        )

    def test_broadcast_multidimensional_queries_and_scalar_queries(self):
        table = self.regular()
        x, y, z = (
            self.tensor([[-0.5], [2.0]]),
            self.tensor([[-1.0, 0.0, 3.0]]),
            self.tensor(1.0),
        )
        self.close(table(x, y, z), self.polynomial(x, y, z))
        self.close(
            table(self.tensor(0.2), self.tensor(0.3), self.tensor(1.0)),
            self.tensor(10.38),
        )

    def test_ragged_grids_interpolate_slice_values_without_resampling(self):
        # Lower slice f=x*y; upper slice samples x^2+y^2 on a different grid.
        lower = Table2D(
            self.tensor([0.0, 2.0]),
            self.tensor([0.0, 2.0]),
            self.tensor([[0.0, 0.0], [0.0, 4.0]]),
        )
        upper = Table2D(
            self.tensor([0.0, 1.0, 2.0]),
            self.tensor([0.0, 1.0, 2.0]),
            self.tensor([[0.0, 1.0, 4.0], [1.0, 2.0, 5.0], [4.0, 5.0, 8.0]]),
        )
        table = Table3D(self.tensor([-1.0, 1.0]), [lower, upper])
        self.close(
            table(
                self.tensor([0.5, 0.5, 0.5]),
                self.tensor([1.5] * 3),
                self.tensor([-1.0, 0.0, 1.0]),
            ),
            [0.75, 1.875, 3.0],
        )

    def test_each_selected_slice_uses_its_own_boundary(self):
        lower = Table2D(
            self.tensor([0.0, 2.0]),
            self.tensor([0.0, 4.0]),
            self.tensor([[0.0, 8.0], [2.0, 10.0]]),
        )
        upper = Table2D(
            self.tensor([1.0, 3.0]),
            self.tensor([2.0, 6.0]),
            self.tensor([[8.0, 16.0], [10.0, 18.0]]),
        )
        table = Table3D(self.tensor([0.0, 1.0]), [lower, upper])
        self.close(
            table(
                self.tensor([0.0, 2.0, -1.0]),
                self.tensor([0.0, 3.0, 10.0]),
                self.tensor([0.5] * 3),
            ),
            [4.0, 9.5, 12.0],
        )

    def test_singleton_inner_and_outer_axes_ignore_finite_off_grid_values(self):
        lower = Table2D(
            self.tensor([1.0]), self.tensor([0.0, 2.0]), self.tensor([[2.0, 6.0]])
        )
        upper = Table2D(
            self.tensor([0.0, 2.0, 4.0]),
            self.tensor([3.0]),
            self.tensor([[10.0], [12.0], [14.0]]),
        )
        table = Table3D(self.tensor([0.0, 2.0]), [lower, upper])
        self.close(
            table(
                self.tensor([-99.0, 99.0]),
                self.tensor([1.0, 1.0]),
                self.tensor([1.0, 1.0]),
            ),
            [7.0, 9.0],
        )
        constant = Table3D(self.tensor([5.0]), [lower])
        self.close(
            constant(
                self.tensor([0.0, 9.0]),
                self.tensor([1.0, 2.0]),
                self.tensor([-99.0, 99.0]),
            ),
            [4.0, 6.0],
        )

    def test_nonfinite_queries_are_invalid_even_on_singleton_axes(self):
        plane = Table2D(self.tensor([0.0]), self.tensor([0.0]), self.tensor([[7.0]]))
        other = Table2D(
            self.tensor([0.0, 1.0]),
            self.tensor([0.0, 1.0]),
            self.tensor([[1.0, 2.0], [3.0, 4.0]]),
        )
        zeros = self.tensor([0.0, 0.0, 0.0, 0.0])
        for table in (
            Table3D(self.tensor([0.0]), [plane]),
            Table3D(self.tensor([0.0, 1.0]), [plane, other]),
        ):
            for axis in range(3):
                queries = [zeros, zeros, zeros]
                queries[axis] = self.tensor([0.0, torch.nan, torch.inf, -torch.inf])
                with self.subTest(table=table, axis=axis):
                    result = table(*queries)
                    self.close(result[:1], [7.0])
                    self.assertTrue(bool(torch.isnan(result[1:]).all()))

    def test_query_gradients_inside_cell_and_outside_bounds(self):
        table = self.regular()
        x, y, z = (self.tensor([value]).requires_grad_() for value in (0.2, 0.3, 1.0))
        table(x, y, z).sum().backward()
        self.close(x.grad, [11.9])  # 2+5y+6z+8yz
        self.close(y.grad, [12.6])  # 3+5x+7z+8xz
        self.close(z.grad, [7.78])  # 4+6x+7y+8xy
        outside = self.tensor([-10.0, 10.0]).requires_grad_()
        table(
            outside, self.tensor([0.0, 0.0]), self.tensor([1.0, 1.0])
        ).sum().backward()
        self.close(outside.grad, [0.0, 0.0])
        lower = Table2D(
            self.tensor([0.0, 2.0]),
            self.tensor([0.0, 2.0]),
            self.tensor([[0.0, 0.0], [0.0, 4.0]]),
        )
        upper = Table2D(
            self.tensor([0.0, 1.0, 2.0]),
            self.tensor([0.0, 1.0, 2.0]),
            self.tensor([[0.0, 1.0, 4.0], [1.0, 2.0, 5.0], [4.0, 5.0, 8.0]]),
        )
        ragged = Table3D(self.tensor([-1.0, 1.0]), [lower, upper])
        queries = [self.tensor([value]).requires_grad_() for value in (0.5, 1.5, 0.0)]
        ragged(*queries).sum().backward()
        for query, expected in zip(queries, (1.25, 1.75, 1.125)):
            self.close(query.grad, [expected])

    def test_float32_values_and_query_dtype_validation(self):
        table = self.regular(torch.float32)
        x, y, z = (
            self.tensor([0.2, 2.0], torch.float32),
            self.tensor([0.3, 2.0], torch.float32),
            self.tensor([1.0, 3.0], torch.float32),
        )
        self.close(table(x, y, z), self.polynomial(x, y, z), atol=2e-5, rtol=2e-6)
        for axis in range(3):
            queries = [x, y, z]
            queries[axis] = queries[axis].to(torch.float64)
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                table(*queries)

    def test_source_slice_and_outer_axis_mutation_do_not_change_packed_data(self):
        axis = self.tensor([0.0, 1.0])
        plane = Table2D(
            self.tensor([0.0, 1.0]),
            self.tensor([0.0, 1.0]),
            self.tensor([[1.0, 2.0], [3.0, 4.0]]),
        )
        table = Table3D(axis, [plane, plane])
        axis.fill_(99.0)
        plane.rows.fill_(88.0)
        plane.columns.fill_(77.0)
        plane.values.zero_()
        self.close(
            table(self.tensor([0.5]), self.tensor([0.5]), self.tensor([0.5])), [2.5]
        )

    def test_invalid_outer_axis_slices_and_mixed_dtypes_are_rejected(self):
        plane = Table2D(self.tensor([0.0]), self.tensor([0.0]), self.tensor([[1.0]]))
        for axis, slices in (
            ([], []),
            ([0.0, 0.0], [plane, plane]),
            ([2.0, 1.0], [plane, plane]),
            ([0.0, torch.nan], [plane, plane]),
            ([0.0, 1.0], [plane]),
            ([0.0], [None]),
        ):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                Table3D(self.tensor(axis), slices)
        with self.assertRaises(ValueError):
            Table3D(self.tensor([0.0], torch.float32), [plane])
        plane.values.fill_(torch.inf)
        with self.assertRaises(ValueError):
            Table3D(self.tensor([0.0]), [plane])

    def test_batch_matches_individual_queries_for_distinct_selected_slices(self):
        table = self.regular()
        x, y, z = (
            self.tensor([-0.5, 1.0, 2.0]),
            self.tensor([0.5, 2.0, 3.0]),
            self.tensor([0.2, 2.5, 4.0]),
        )
        single = torch.stack([table(x[i], y[i], z[i]) for i in range(3)])
        self.close(table(x, y, z), single)
