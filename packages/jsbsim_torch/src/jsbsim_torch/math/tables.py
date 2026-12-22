"""Batched 1D/2D/3D tables, endpoint clamping like FGTable (NUM-010)."""

import torch
from torch import Tensor

from ..profiling import physics_phase


def _axis(axis: Tensor) -> Tensor:
    if (
        axis.ndim != 1
        or axis.numel() < 1
        or axis.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Breakpoints must be a nonempty float32/float64 vector")
    if not bool(torch.isfinite(axis).all()) or not bool((axis[1:] > axis[:-1]).all()):
        raise ValueError("Breakpoints must be finite and strictly increasing")
    return axis.detach().clone().contiguous()


def _same(reference: Tensor, value: Tensor):
    if value.device != reference.device or value.dtype != reference.dtype:
        raise ValueError("Table values/queries must share device and dtype")


def _interval(axis: Tensor, query: Tensor):
    _same(axis, query)
    if axis.numel() == 1:
        index = torch.zeros_like(query, dtype=torch.long)
        return index, index, torch.zeros_like(query)
    upper = torch.searchsorted(axis, query.contiguous()).clamp(1, axis.numel() - 1)
    lower = upper - 1
    start = axis[lower]
    fraction = ((query - start) / (axis[upper] - start)).clamp(0, 1)
    return lower, upper, fraction


class Table1D:
    def __init__(self, rows: Tensor, values: Tensor):
        self.rows = _axis(rows)
        _same(rows, values)
        if values.shape != rows.shape or not bool(torch.isfinite(values).all()):
            raise ValueError("1D table values must be finite with shape [rows]")
        self.values = values.detach().clone()

    @physics_phase("Table lookup")
    def __call__(self, query: Tensor) -> Tensor:
        lo, hi, f = _interval(self.rows, query)
        result = torch.lerp(self.values[lo], self.values[hi], f)
        return torch.where(torch.isfinite(query), result, torch.nan)


class Table2D:
    def __init__(self, rows: Tensor, columns: Tensor, values: Tensor):
        self.rows, self.columns = _axis(rows), _axis(columns)
        _same(rows, columns)
        _same(rows, values)
        if values.shape != (rows.numel(), columns.numel()) or not bool(
            torch.isfinite(values).all()
        ):
            raise ValueError(
                "2D table values must be finite with shape [rows, columns]"
            )
        self.values = values.detach().clone()

    @physics_phase("Table lookup")
    def __call__(self, row_query: Tensor, column_query: Tensor) -> Tensor:
        row_query, column_query = torch.broadcast_tensors(row_query, column_query)
        r0, r1, rf = _interval(self.rows, row_query)
        c0, c1, cf = _interval(self.columns, column_query)
        left = torch.lerp(self.values[r0, c0], self.values[r1, c0], rf)
        right = torch.lerp(self.values[r0, c1], self.values[r1, c1], rf)
        result = torch.lerp(left, right, cf)
        return torch.where(
            torch.isfinite(row_query) & torch.isfinite(column_query), result, torch.nan
        )


class _PackedAxis:
    """Search different fixed breakpoint grids with one batched searchsorted."""

    def __init__(self, axes):
        self.grid = torch.nn.utils.rnn.pad_sequence(
            axes, batch_first=True, padding_value=torch.inf
        )
        self.last = torch.tensor(
            [a.numel() - 1 for a in axes], device=self.grid.device, dtype=torch.long
        )[:, None]
        self.nonconstant = self.last > 0 if any(a.numel() == 1 for a in axes) else None

    def interval(self, query):
        upper = torch.minimum(
            torch.searchsorted(self.grid, query).clamp_min(1), self.last
        )
        lower = upper - 1
        if self.nonconstant is not None:
            lower = lower.clamp_min(0)
        start = self.grid.gather(1, lower)
        stop = self.grid.gather(1, upper)
        # Singleton axes are constant even for queries outside their sole knot.
        span = stop - start
        if self.nonconstant is not None:
            span = torch.where(self.nonconstant, span, 1.0)
        fraction = ((query - start) / span).clamp(0, 1)
        if self.nonconstant is not None:
            fraction = torch.where(self.nonconstant, fraction, 0.0)
        return lower, upper, fraction


class PackedTables:
    """Evaluate independent 1D or 2D XML tables over [table, environment].

    Only the axes are padded. Flat offsets preserve each table's original
    knots and avoid allocating the cross product of the largest grids.
    """

    def __init__(self, tables):
        self.rows = _PackedAxis([t.rows for t in tables])
        self.columns = (
            _PackedAxis([t.columns for t in tables])
            if isinstance(tables[0], Table2D)
            else None
        )
        self.values = torch.cat([t.values.reshape(-1) for t in tables])
        sizes = torch.tensor(
            [t.values.numel() for t in tables],
            device=self.values.device,
            dtype=torch.long,
        )
        self.offsets = (sizes.cumsum(0) - sizes)[:, None]
        if self.columns is not None:
            self.strides = self.columns.last + 1

    @physics_phase("Table lookup", kernel=True)
    def __call__(self, rows, columns=None):
        r0, r1, rf = self.rows.interval(rows)
        valid = torch.isfinite(rows)
        if self.columns is None:
            result = torch.lerp(
                self.values[self.offsets + r0], self.values[self.offsets + r1], rf
            )
        else:
            c0, c1, cf = self.columns.interval(columns)
            start = self.offsets + r0 * self.strides
            end = self.offsets + r1 * self.strides
            left = torch.lerp(self.values[start + c0], self.values[end + c0], rf)
            right = torch.lerp(self.values[start + c1], self.values[end + c1], rf)
            result = torch.lerp(left, right, cf)
            valid = valid & torch.isfinite(columns)
        return torch.where(valid, result, torch.nan)


class Table3D:
    """Outer breakpoints and 2D slices, allowing a different grid in each slice.

    Evaluates row/column in BOTH selected slices, clamping to each slice's own
    bounds, then interpolates along the outer/table axis. On a shared grid this
    is trilinear interpolation. Construction packs padded grids once; evaluation
    gathers only the two selected slices, with no Python environment/slice loop.
    Shared grids reuse the ordinary 1D interval search without query-grid copies.
    Table data is fixed model configuration; queries retain interior gradients.
    """

    def __init__(self, tables: Tensor, slices):
        self.tables = _axis(tables)
        slices = tuple(slices)
        if len(slices) != self.tables.numel() or not all(
            isinstance(s, Table2D) for s in slices
        ):
            raise ValueError("3D tables require one Table2D slice per outer breakpoint")
        # Revalidate and own the data even if a source Table2D was later mutated.
        owned = []
        for source in slices:
            _same(self.tables, source.rows)
            owned.append(Table2D(source.rows, source.columns, source.values))
        self._shared_grid = all(
            torch.equal(s.rows, owned[0].rows)
            and torch.equal(s.columns, owned[0].columns)
            for s in owned[1:]
        )
        row_counts = [s.rows.numel() for s in owned]
        column_counts = [s.columns.numel() for s in owned]
        count, rows, columns = len(owned), max(row_counts), max(column_counts)
        self._row_counts = torch.tensor(
            row_counts, device=tables.device, dtype=torch.long
        )
        self._column_counts = torch.tensor(
            column_counts, device=tables.device, dtype=torch.long
        )
        # +Inf padding keeps sorted axes; interval indices are capped by counts.
        self._rows = tables.new_full((count, rows), torch.inf)
        self._columns = tables.new_full((count, columns), torch.inf)
        self._values = tables.new_zeros((count, rows, columns))
        for i, source in enumerate(owned):
            r, c = row_counts[i], column_counts[i]
            self._rows[i, :r] = source.rows
            self._columns[i, :c] = source.columns
            self._values[i, :r, :c] = source.values

    @staticmethod
    def _plane_interval(axes, counts, plane, query):
        selected = axes[plane].contiguous()
        upper = torch.searchsorted(selected, query.unsqueeze(-1).contiguous()).squeeze(
            -1
        )
        upper = torch.minimum(upper.clamp_min(1), counts[plane] - 1)
        lower = (upper - 1).clamp_min(0)
        start, stop = axes[plane, lower], axes[plane, upper]
        span = torch.where(upper != lower, stop - start, 1.0)
        fraction = torch.where(
            upper != lower, ((query - start) / span).clamp(0, 1), 0.0
        )
        return lower, upper, fraction

    def _plane_value(self, plane, row, column):
        if self._shared_grid:
            r0, r1, rf = _interval(self._rows[0], row)
            c0, c1, cf = _interval(self._columns[0], column)
        else:
            r0, r1, rf = self._plane_interval(self._rows, self._row_counts, plane, row)
            c0, c1, cf = self._plane_interval(
                self._columns, self._column_counts, plane, column
            )
        left = torch.lerp(self._values[plane, r0, c0], self._values[plane, r1, c0], rf)
        right = torch.lerp(self._values[plane, r0, c1], self._values[plane, r1, c1], rf)
        return torch.lerp(left, right, cf)

    @physics_phase("Table lookup")
    def __call__(
        self, row_query: Tensor, column_query: Tensor, table_query: Tensor
    ) -> Tensor:
        for query in (row_query, column_query, table_query):
            _same(self.tables, query)
        row, column, table = torch.broadcast_tensors(
            row_query, column_query, table_query
        )
        lo, hi, fraction = _interval(self.tables, table)
        result = torch.lerp(
            self._plane_value(lo, row, column),
            self._plane_value(hi, row, column),
            fraction,
        )
        valid = torch.isfinite(row) & torch.isfinite(column) & torch.isfinite(table)
        return torch.where(valid, result, torch.nan)
