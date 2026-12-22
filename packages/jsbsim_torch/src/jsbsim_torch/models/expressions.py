"""Strict, build-once JSBSim function subset (FDM-008/009, BKE-006).

This is an expression importer, NOT an aircraft XML loader. XML/property
quantities retain their declared source units; conversion belongs at boundaries.
There is no eval(), dynamic code loading or property default-to-zero behavior.
"""

import hashlib
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import torch
from torch import Tensor

from ..math.tables import PackedTables, Table1D, Table2D, Table3D
from ..profiling import physics_phase


class UnsupportedModelError(ValueError):
    """A model requests semantics outside the explicitly supported subset."""


def _children(element):
    return [child for child in element if child.tag != "description"]


def _attributes(element, allowed=()):
    unknown = set(element.attrib) - set(allowed)
    if unknown:
        raise UnsupportedModelError(
            f"<{element.tag}> unsupported attributes: {sorted(unknown)}"
        )


@dataclass(frozen=True)
class _Node:
    kind: str
    args: tuple = ()
    value: float = 0.0
    name: str = ""
    table: object = None
    lookup_key: int | None = None

    def references(self):
        if self.kind == "property":
            return {self.name}
        return set().union(*(arg.references() for arg in self.args))

    def tables(self):
        if self.kind == "table":
            yield self
        for arg in self.args:
            yield from arg.tables()

    def evaluate(self, properties, prototype, lookups):
        if self.kind == "value":
            return torch.full_like(prototype, self.value)
        if self.kind == "property":
            value = properties[self.name]
            return value if self.value > 0 else -value
        if self.kind == "table" and self.lookup_key in lookups:
            return lookups[self.lookup_key]
        args = [arg.evaluate(properties, prototype, lookups) for arg in self.args]
        if self.kind == "table":
            return self.table(*args)
        if self.kind in ("sum", "product", "difference", "min", "max"):
            result = args[0]
            for value in args[1:]:
                if self.kind == "sum":
                    result = result + value
                elif self.kind == "product":
                    result = result * value
                elif self.kind == "difference":
                    result = result - value
                elif self.kind == "min":
                    result = torch.minimum(result, value)
                else:
                    result = torch.maximum(result, value)
            return result
        if self.kind == "quotient":
            # FGFunction returns +HUGE_VAL for a zero denominator.
            return torch.where(args[1] != 0, args[0] / args[1], torch.inf)
        if self.kind == "pow":
            return torch.pow(args[0], args[1])
        if self.kind == "atan2":
            return torch.atan2(args[0], args[1])
        if self.kind == "sqrt":
            return torch.where(
                args[0] >= 0, torch.sqrt(args[0].clamp_min(0)), -torch.inf
            )
        return {
            "abs": torch.abs,
            "sin": torch.sin,
            "cos": torch.cos,
            "tan": torch.tan,
            "toradians": torch.deg2rad,
            "todegrees": torch.rad2deg,
        }[self.kind](args[0])


def _numeric_rows(element):
    if list(element):
        raise UnsupportedModelError(
            "tableData must contain only numeric text; nested 4D+ tables are not supported"
        )
    rows = [
        [float(word) for word in line.split()]
        for line in (element.text or "").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("Table data is empty")
    return rows


def _table_2d(element, device, dtype):
    rows = _numeric_rows(element)
    columns = rows[0]
    if len(rows) < 2 or any(len(row) != len(columns) + 1 for row in rows[1:]):
        raise ValueError("Malformed 2D table header/rows")
    make = lambda value: torch.tensor(value, device=device, dtype=dtype)
    return Table2D(
        make([r[0] for r in rows[1:]]), make(columns), make([r[1:] for r in rows[1:]])
    )


def _compile_table(element, device, dtype, table_keys):
    variables, data = element.findall("independentVar"), element.findall("tableData")
    dimension = len(variables)
    if dimension not in (1, 2, 3) or len(_children(element)) != dimension + len(data):
        raise UnsupportedModelError(
            "Tables require only 1D/2D/3D independentVar and tableData entries"
        )
    if (dimension < 3 and len(data) != 1) or (dimension == 3 and len(data) < 2):
        raise UnsupportedModelError(
            "1D/2D tables require one tableData; 3D requires at least two slices"
        )
    for variable in variables:
        _attributes(variable, ("lookup",))
        if list(variable):
            raise UnsupportedModelError("independentVar must contain a property name")
    if dimension == 1:
        if variables[0].get("lookup", "row") != "row":
            raise UnsupportedModelError("1D table requires row lookup")
    else:
        order = ("row", "column", "table")[:dimension]
        lookups = {v.get("lookup"): v for v in variables}
        if set(lookups) != set(order):
            raise UnsupportedModelError(
                f"{dimension}D table requires unique {', '.join(order)} lookups"
            )
        variables = [lookups[name] for name in order]
    args = []
    for variable in variables:
        prop = ET.Element("property")
        prop.text = variable.text
        args.append(_compile(prop, device, dtype, table_keys))
    make = lambda value: torch.tensor(value, device=device, dtype=dtype)
    if dimension == 1:
        _attributes(data[0])
        rows = _numeric_rows(data[0])
        if any(len(row) != 2 for row in rows):
            raise ValueError("1D rows require breakpoint and value")
        table = Table1D(make([r[0] for r in rows]), make([r[1] for r in rows]))
    elif dimension == 2:
        _attributes(data[0])
        table = _table_2d(data[0], device, dtype)
    else:
        breakpoints, slices = [], []
        for index, leaf in enumerate(data):
            try:
                _attributes(leaf, ("breakPoint",))
                text = leaf.get("breakPoint")
                if text is None:
                    raise UnsupportedModelError("missing breakPoint")
                breakpoint = float(text)
                if not math.isfinite(breakpoint):
                    raise ValueError("breakPoint must be finite")
                plane = _table_2d(leaf, device, dtype)
            except UnsupportedModelError as error:
                raise UnsupportedModelError(f"3D slice {index}: {error}") from error
            except ValueError as error:
                raise ValueError(f"3D slice {index}: {error}") from error
            breakpoints.append(breakpoint)
            slices.append(plane)
        table = Table3D(make(breakpoints), slices)
    return _Node("table", tuple(args), table=table, lookup_key=next(table_keys))


def _compile(element, device, dtype, table_keys):
    kind = element.tag
    _attributes(element)
    children = _children(element)
    if kind in ("value", "property"):
        if children:
            raise UnsupportedModelError(f"<{kind}> cannot contain expressions")
        text = (element.text or "").strip()
        if kind == "value":
            value = float(text)
            if not math.isfinite(value):
                raise ValueError("Expression constants must be finite")
            return _Node(kind, value=value)
        sign = -1.0 if text.startswith("-") else 1.0
        name = text[1:] if sign < 0 else text
        if not name:
            raise ValueError("Property name cannot be empty")
        return _Node(kind, name=name, value=sign)
    if kind == "table":
        return _compile_table(element, device, dtype, table_keys)
    variadic = {"sum", "product", "difference", "min", "max"}
    unary = {"abs", "sin", "cos", "tan", "sqrt", "toradians", "todegrees"}
    binary = {"quotient", "pow", "atan2"}
    if kind not in variadic | unary | binary:
        raise UnsupportedModelError(f"Unsupported expression <{kind}>")
    expected = 1 if kind in unary else 2
    if (kind in variadic and not children) or (
        kind not in variadic and len(children) != expected
    ):
        raise ValueError(f"Incorrect argument count for <{kind}>")
    if kind in variadic and len(children) == 1:
        return _compile(children[0], device, dtype, table_keys)
    return _Node(
        kind, tuple(_compile(child, device, dtype, table_keys) for child in children)
    )


def _table_groups(nodes, external):
    """Only external inputs are available before the topological evaluation."""
    groups = {1: [], 2: []}
    for root in nodes:
        for node in root.tables():
            if len(node.args) in groups and node.references() <= external:
                groups[len(node.args)].append(node)
    for group in groups.values():
        if len(group) < 2:
            continue
        tables = tuple(node.table for node in group)
        # Avoid excessive axis padding for graphs with very uneven grid sizes.
        axes = [t.rows for t in tables]
        if isinstance(tables[0], Table2D):
            axes.extend(t.columns for t in tables)
        if max(a.numel() for a in axes) * len(axes) > 8 * sum(a.numel() for a in axes):
            continue
        queries = tuple(zip(*(node.args for node in group), strict=True))
        yield tuple(node.lookup_key for node in group), queries, PackedTables(tables)


class FunctionGraph:
    """Pure named functions; dependencies are sorted once, independent of XML order."""

    def __init__(
        self,
        functions,
        *,
        device="cpu",
        dtype=torch.float32,
        source_license: str | None = None,
    ):
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Functions require float32/float64")
        self.device = torch.empty(0, device=device).device
        self.dtype = dtype
        if source_license is not None and (
            not isinstance(source_license, str) or not source_license.strip()
        ):
            raise ValueError(
                "source_license must be a nonempty attribution string when supplied"
            )
        self._source_license = source_license
        self._source_path = None
        self._digest_kind = "serialized-function-elements"
        digest = hashlib.sha256()
        nodes = {}
        table_keys = count()
        for function in functions:
            digest.update(ET.tostring(function, encoding="utf-8"))
            if function.tag != "function":
                raise UnsupportedModelError(
                    f"Expected <function>, got <{function.tag}>"
                )
            _attributes(function, ("name",))
            name = function.get("name", "").strip()
            if not name or name in nodes:
                raise ValueError(f"Empty or duplicate function name: {name!r}")
            children = _children(function)
            if len(children) != 1:
                raise UnsupportedModelError(
                    f"Function {name!r} requires exactly one expression"
                )
            nodes[name] = _compile(children[0], self.device, dtype, table_keys)
        self._source_digest = digest.hexdigest()
        self._ordered = []
        visiting, complete = set(), set()

        def visit(name):
            if name in complete:
                return
            if name in visiting:
                raise ValueError(f"Cyclic function dependency: {name}")
            visiting.add(name)
            for dependency in sorted(nodes[name].references() & nodes.keys()):
                visit(dependency)
            visiting.remove(name)
            complete.add(name)
            self._ordered.append((name, nodes[name]))

        for name in nodes:
            visit(name)
        self.required_properties = frozenset(
            set().union(*(n.references() for n in nodes.values())) - nodes.keys()
        )
        self._inputs = sorted(self.required_properties)
        self._groups = tuple(_table_groups(nodes.values(), self.required_properties))

    @classmethod
    def from_xml(cls, xml: str, **kwargs):
        root = ET.fromstring(xml)
        if root.tag != "functions":
            raise UnsupportedModelError(
                "Expected <functions>; full aircraft import is not implemented"
            )
        _attributes(root)
        graph = cls(_children(root), **kwargs)
        graph._source_digest = hashlib.sha256(xml.encode("utf-8")).hexdigest()
        graph._digest_kind = "utf8-xml-text"
        return graph

    @classmethod
    def from_file(cls, path: str | Path, **kwargs):
        path = Path(path)
        contents = path.read_bytes()
        graph = cls.from_xml(contents.decode("utf-8"), **kwargs)
        graph._source_path = str(path.resolve())
        graph._source_digest = hashlib.sha256(contents).hexdigest()
        graph._digest_kind = "source-file-bytes"
        return graph

    def report(self):
        """Source attribution and boundary defaults; no full-aircraft compatibility claim."""
        return {
            "format": "jsbsim-function-subset/v1",
            "source_path": self._source_path,
            "sha256": self._source_digest,
            "digest_kind": self._digest_kind,
            "source_license": self._source_license,
            "functions": [name for name, _ in self._ordered],
            "required_properties": sorted(self.required_properties),
            "property_units": "caller-declared source units; no implicit conversion",
            "table_boundary": "endpoint clamp",
            "supported_table_dimensions": [1, 2, 3],
            "table_3d_grid": "independent row/column grids per slice; no resampling",
            "unsupported_fields": "reject",
        }

    @physics_phase("XML expressions", kernel=True)
    def evaluate(
        self, properties: dict[str, Tensor], prototype: Tensor
    ) -> dict[str, Tensor]:
        if (
            prototype.ndim != 1
            or prototype.device != self.device
            or prototype.dtype != self.dtype
        ):
            raise ValueError("Prototype must be [N] on graph device/dtype")
        context = dict(properties)
        # All operations preserve the prototype shape, dtype and device. Validate
        # each external input once even when many functions read the same signal.
        for name in self._inputs:
            if name not in context:
                raise KeyError(f"Missing model property: {name}")
            value = context[name]
            if (
                not isinstance(value, Tensor)
                or value.shape != prototype.shape
                or value.device != self.device
                or value.dtype != self.dtype
            ):
                raise ValueError(
                    f"Property {name!r} must share prototype [N], device and dtype"
                )
        lookups = {}
        for keys, queries, packed in self._groups:
            inputs = [
                torch.stack([arg.evaluate(context, prototype, lookups) for arg in axis])
                for axis in queries
            ]
            for key, value in zip(keys, packed(*inputs).unbind(0), strict=True):
                lookups[key] = value
        result = {}
        for name, node in self._ordered:
            value = node.evaluate(context, prototype, lookups)
            # Direct property outputs must still be independent of the input,
            # and unbound table views must not escape into caller-owned results.
            if (
                node.kind == "property" and node.value > 0
            ) or node.lookup_key in lookups:
                value = value.clone()
            context[name] = result[name] = value
        return result
