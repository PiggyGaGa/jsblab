"""Shared scalar and triplet readers for the supported JSBSim XML sections."""

import math
from xml.etree.ElementTree import Element

from ..math.units import convert
from .expressions import UnsupportedModelError

Vector3 = tuple[float, float, float]


def _check_batch_size(num_envs: int) -> None:
    if type(num_envs) is not int or num_envs < 1:
        raise ValueError("num_envs must be a positive integer.")


def _child(parent: Element, tag: str) -> Element | None:
    elements = parent.findall(tag)
    if len(elements) > 1:
        raise ValueError(f"Duplicate <{tag}> in <{parent.tag}>.")
    return elements[0] if elements else None


def _required(parent: Element, tag: str) -> Element:
    element = _child(parent, tag)
    if element is None:
        raise ValueError(f"Missing <{tag}> in <{parent.tag}>.")
    return element


def _number(element: Element) -> float:
    if len(element) or element.text is None:
        raise ValueError(f"<{element.tag}> requires one numeric value.")
    number = float(element.text)
    if not math.isfinite(number):
        raise ValueError(f"<{element.tag}> must be finite.")
    return number


def _value(
    parent: Element,
    tag: str,
    source_unit: str,
    si_unit: str,
    *,
    default: float | None = None,
) -> float:
    element = _child(parent, tag) if default is not None else _required(parent, tag)
    if element is None:
        assert default is not None
        return default
    result = float(
        convert(_number(element), element.get("unit") or source_unit, si_unit)
    )
    if not math.isfinite(result):
        raise ValueError(f"<{tag}> overflowed during unit conversion.")
    return result


def _triplet(element: Element, source_unit: str, si_unit: str) -> Vector3:
    source = element.get("unit") or source_unit

    def coordinate(axis: str, angle: str) -> float:
        child = _child(element, axis)
        if child is None:
            child = _child(element, angle)
        if child is None:
            return 0.0
        if child.get("unit") is not None:
            raise UnsupportedModelError(
                f"Specify the unit on the enclosing <{element.tag}>."
            )
        result = float(convert(_number(child), source, si_unit))
        if not math.isfinite(result):
            raise ValueError(
                f"<{element.tag}> triplet overflowed during unit conversion."
            )
        return result

    return coordinate("x", "roll"), coordinate("y", "pitch"), coordinate("z", "yaw")


def _location(element: Element) -> Vector3:
    """Convert structural coordinates to FRD about the same datum."""
    x, y, z = _triplet(element, "IN", "M")
    return -x, y, -z
