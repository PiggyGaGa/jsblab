"""Feedforward JSBSim aircraft controls with explicitly locked mechanisms."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from xml.etree.ElementTree import Element

import torch
from torch import Tensor

from ..profiling import physics_phase
from ._jsbsim_values import _child, _number, _required, _value
from .expressions import UnsupportedModelError


def _text(element: Element) -> str:
    text = (element.text or "").strip()
    if len(element) or not text:
        raise ValueError(f"<{element.tag}> must contain a property name.")
    return text


def _bounds(element: Element) -> tuple[float, float]:
    return _number(_required(element, "min")), _number(_required(element, "max"))


def _degree_alias(name: str) -> str | None:
    if name.endswith("-rad"):
        return name[:-4] + "-deg"
    if name.endswith("-deg"):
        return name[:-4] + "-rad"
    return None


@dataclass(frozen=True)
class _Control:
    input_names: tuple[str, ...]
    output: str
    aliases: tuple[str, ...]
    gain: float
    clip: tuple[float, float] | None = None
    scale: tuple[float, float, float, float] | None = None
    zero_centered: bool = True
    fixed_position: float | None = None

    def evaluate(self, properties: Mapping[str, Tensor], prototype: Tensor) -> Tensor:
        if self.fixed_position is not None:
            return torch.full_like(prototype, self.fixed_position)
        value = sum(properties[name] for name in self.input_names)
        if self.scale is not None:
            lo, hi, out_lo, out_hi = self.scale
            if self.zero_centered:
                value = value * torch.where(
                    value < 0, out_lo / lo if lo else 0.0, out_hi / hi if hi else 0.0
                )
            else:
                value = out_lo + (value - lo) * ((out_hi - out_lo) / (hi - lo))
        value = value * self.gain
        return value if self.clip is None else value.clamp(*self.clip)


class FlightControls:
    def __init__(self, root: Element, locked_positions: Mapping[str, float]):
        controls = []
        external: set[str] = set()
        outputs: set[str] = set()
        unused_locks = set(locked_positions)
        for channel in root:
            if channel.tag != "channel" or set(channel.attrib) - {"name"}:
                raise UnsupportedModelError(
                    "Only unconditional flight-control channels are supported."
                )
            for node in channel:
                control = self._read_control(node, locked_positions)
                if node.tag == "kinematic":
                    unused_locks.discard(control.output)
                external.update(set(control.input_names) - outputs)
                names = {control.output, *control.aliases}
                if (alias := _degree_alias(control.output)) is not None:
                    names.add(alias)
                if names & (outputs | external):
                    raise UnsupportedModelError(
                        "Flight-control properties need one feedforward writer."
                    )
                outputs.update(names)
                controls.append(control)
        if unused_locks:
            raise ValueError(
                f"Unused flight-control position locks: {sorted(unused_locks)}."
            )
        self._controls = tuple(controls)
        self.inputs = tuple(sorted(external))
        self.outputs = frozenset(outputs)

    @staticmethod
    def _read_control(node: Element, locked: Mapping[str, float]) -> _Control:
        kind = node.tag
        allowed = {"input", "output", "clipto"}
        if kind == "aerosurface_scale":
            allowed |= {"domain", "range", "gain", "zero_centered"}
        elif kind == "kinematic":
            allowed |= {"traverse"}
        elif kind != "summer":
            raise UnsupportedModelError(
                f"Unsupported flight-control component <{kind}>."
            )
        if any(child.tag not in allowed for child in node) or set(node.attrib) - {
            "name"
        }:
            raise UnsupportedModelError(f"Unsupported configuration in <{kind}>.")
        name = node.get("name", "")
        if not name.strip():
            raise ValueError(f"<{kind}> requires a name.")
        implied = name if "/" in name else "fcs/" + "-".join(name.lower().split())
        explicit = tuple(_text(child) for child in node.findall("output"))
        output = explicit[0] if explicit else implied
        aliases = tuple(
            dict.fromkeys(alias for alias in (*explicit, implied) if alias != output)
        )
        inputs = tuple(_text(child) for child in node.findall("input"))
        if not inputs or (kind != "summer" and len(inputs) != 1):
            raise ValueError(f"Invalid input count in <{kind}>.")
        clip_node = _child(node, "clipto")
        clip = None if clip_node is None else _bounds(clip_node)
        if clip is not None and clip[0] > clip[1]:
            raise ValueError("Flight-control clipping bounds must be ordered.")

        if kind == "kinematic":
            if output not in locked or clip is not None:
                raise UnsupportedModelError(
                    f"Kinematic output {output!r} requires a fixed position."
                )
            settings = _required(node, "traverse").findall("setting")
            positions = [
                _number(_required(setting, "position")) for setting in settings
            ]
            if locked[output] not in positions:
                raise ValueError(f"Lock for {output!r} must be a declared detent.")
            return _Control((), output, aliases, 1.0, fixed_position=locked[output])
        if kind == "summer":
            return _Control(inputs, output, aliases, 1.0, clip=clip)

        domain = _child(node, "domain")
        lo, hi = (-1.0, 1.0) if domain is None else _bounds(domain)
        out_lo, out_hi = _bounds(_required(node, "range"))
        center = _child(node, "zero_centered")
        zero = center is None or _text(center) in {"true", "1"}
        if lo >= hi or (
            zero
            and (
                lo > 0
                or hi < 0
                or (lo == 0 and out_lo != 0)
                or (hi == 0 and out_hi != 0)
            )
        ):
            raise ValueError("Invalid aerosurface scale domain.")
        return _Control(
            inputs,
            output,
            aliases,
            _value(node, "gain", "1", "1", default=1.0),
            clip=clip,
            scale=(lo, hi, out_lo, out_hi),
            zero_centered=zero,
        )

    @physics_phase("Flight controls")
    def evaluate(
        self, properties: dict[str, Tensor], prototype: Tensor
    ) -> dict[str, Tensor]:
        values = dict(properties)
        for control in self._controls:
            value = control.evaluate(values, prototype)
            for name in (control.output, *control.aliases):
                values[name] = value
            alias = _degree_alias(control.output)
            if alias is not None:
                factor = 180 / math.pi if alias.endswith("-deg") else math.pi / 180
                values[alias] = value * factor
        return values
