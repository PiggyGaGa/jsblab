"""Convert aircraft geometry, dry mass, and fixed liquid-tank data to SI."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from xml.etree.ElementTree import Element

import torch

from ..dynamics.fuel import FuelTankBank
from ..dynamics.mass import MassProperties
from ._jsbsim_values import (
    Vector3,
    _check_batch_size,
    _child,
    _location,
    _required,
    _value,
)
from .aircraft_xml import AircraftXml
from .expressions import UnsupportedModelError

Matrix3 = tuple[Vector3, Vector3, Vector3]


@dataclass(frozen=True)
class AircraftGeometry:
    """Lengths, areas, angles, and FRD reference locations in SI."""

    wing_area_m2: float
    wingspan_m: float
    chord_m: float
    wing_incidence_rad: float
    horizontal_tail_area_m2: float
    horizontal_tail_arm_m: float
    vertical_tail_area_m2: float
    vertical_tail_arm_m: float
    locations_frd_m: Mapping[str, Vector3]


@dataclass(frozen=True)
class PointMass:
    mass_kg: float
    location_frd_m: Vector3


@dataclass(frozen=True)
class LiquidTank:
    capacity_kg: float
    initial_kg: float
    location_frd_m: Vector3
    specific_inertia_m2: float


@dataclass(frozen=True)
class AircraftParameters:
    """SI data at the fixed airframe datum, with empty mass and fuel separate."""

    geometry: AircraftGeometry
    empty_mass_kg: float
    empty_cg_frd_m: Vector3
    empty_inertia_kg_m2: Matrix3
    point_masses: tuple[PointMass, ...]
    tanks: tuple[LiquidTank, ...]

    def build_dry_mass(
        self,
        num_envs: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> MassProperties:
        """Combine the empty aircraft and XML point loads in a batch."""
        _check_batch_size(num_envs)
        masses = (self.empty_mass_kg, *(point.mass_kg for point in self.point_masses))
        locations = (
            self.empty_cg_frd_m,
            *(point.location_frd_m for point in self.point_masses),
        )
        inertias = torch.zeros((len(masses), 3, 3), device=device, dtype=dtype)
        inertias[0] = torch.tensor(self.empty_inertia_kg_m2, device=device, dtype=dtype)
        return MassProperties.from_components(
            torch.tensor(masses, device=device, dtype=dtype).expand(num_envs, -1),
            torch.tensor(locations, device=device, dtype=dtype).expand(
                num_envs, -1, -1
            ),
            inertias.expand(num_envs, -1, -1, -1),
        )

    def build_fuel_bank(
        self,
        num_envs: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple[FuelTankBank, torch.Tensor] | None:
        """Build the fixed reservoirs and an owned initial contents batch."""
        _check_batch_size(num_envs)
        if not self.tanks:
            return None
        capacity = torch.tensor(
            [tank.capacity_kg for tank in self.tanks], device=device, dtype=dtype
        ).expand(num_envs, -1)
        contents = (
            torch.tensor(
                [tank.initial_kg for tank in self.tanks], device=device, dtype=dtype
            )
            .expand(num_envs, -1)
            .clone()
        )
        locations = torch.tensor(
            [tank.location_frd_m for tank in self.tanks], device=device, dtype=dtype
        ).expand(num_envs, -1, -1)
        specific = torch.tensor(
            [tank.specific_inertia_m2 for tank in self.tanks],
            device=device,
            dtype=dtype,
        )
        specific = specific[:, None, None] * torch.eye(3, device=device, dtype=dtype)
        bank = FuelTankBank(
            capacity,
            torch.zeros_like(capacity),
            locations,
            specific.expand(num_envs, -1, -1, -1),
        )
        if not bool(bank.valid_contents(contents).all()):
            raise ValueError(
                "Initial fuel contents do not fit the batched tank capacity."
            )
        return bank, contents


def _geometry(metrics: Element) -> AircraftGeometry:
    area = _value(metrics, "wingarea", "FT2", "M2")
    span = _value(metrics, "wingspan", "FT", "M")
    chord = _value(metrics, "chord", "FT", "M")
    if min(area, span, chord) <= 0:
        raise ValueError("Wing area, span, and chord must be positive.")
    horizontal_tail_area = _value(metrics, "htailarea", "FT2", "M2", default=0.0)
    vertical_tail_area = _value(metrics, "vtailarea", "FT2", "M2", default=0.0)
    if min(horizontal_tail_area, vertical_tail_area) < 0:
        raise ValueError("Tail areas must be nonnegative.")
    locations = {}
    for element in metrics.findall("location"):
        name = element.get("name")
        if not name or name in locations:
            raise ValueError("Metric locations need unique, nonempty names.")
        locations[name] = _location(element)
    return AircraftGeometry(
        area,
        span,
        chord,
        _value(metrics, "wing_incidence", "RAD", "RAD", default=0.0),
        horizontal_tail_area,
        _value(metrics, "htailarm", "FT", "M", default=0.0),
        vertical_tail_area,
        _value(metrics, "vtailarm", "FT", "M", default=0.0),
        MappingProxyType(locations),
    )


def _inertia(balance: Element) -> Matrix3:
    ixx, iyy, izz = (
        _value(balance, name, "SLUG*FT2", "KG*M2") for name in ("ixx", "iyy", "izz")
    )
    ixy, ixz, iyz = (
        _value(balance, name, "SLUG*FT2", "KG*M2", default=0.0)
        for name in ("ixy", "ixz", "iyz")
    )
    convention = balance.get("negated_crossproduct_inertia", "true")
    if convention not in {"true", "false"}:
        raise ValueError("negated_crossproduct_inertia must be true or false.")
    # Match FGMassBalance's matrix entries after conversion to body axes.
    if convention == "true":
        ixy, iyz = -ixy, -iyz
    else:
        ixz = -ixz
    return ((ixx, ixy, ixz), (ixy, iyy, iyz), (ixz, iyz, izz))


def _point_mass(element: Element) -> PointMass:
    if any(child.tag not in {"weight", "location"} for child in element):
        raise UnsupportedModelError(
            "Only point loads without an intrinsic mass shape are supported."
        )
    mass = _value(element, "weight", "LBS", "KG")
    if mass < 0:
        raise ValueError("Point mass must be nonnegative.")
    return PointMass(mass, _location(_required(element, "location")))


def _tank(element: Element) -> LiquidTank:
    if element.get("type") != "FUEL":
        raise UnsupportedModelError("Only fixed liquid fuel tanks are supported.")
    supported = {"capacity", "contents", "location", "radius", "inertia_factor"}
    for child in element:
        if child.tag not in supported:
            raise UnsupportedModelError(
                f"Unsupported liquid fuel tank field <{child.tag}>."
            )
    capacity = _value(element, "capacity", "LBS", "KG")
    initial = _value(element, "contents", "LBS", "KG", default=0.0)
    if capacity <= 0 or not 0 <= initial <= capacity:
        raise ValueError("Fuel tank requires positive capacity and bounded contents.")
    radius = _value(element, "radius", "IN", "M", default=0.0)
    factor = _value(element, "inertia_factor", "1", "1", default=1.0)
    specific_inertia = 0.4 * factor * radius * radius
    if radius < 0 or factor < 0 or not math.isfinite(specific_inertia):
        raise ValueError(
            "Fuel tank radius and inertia factor must give a finite nonnegative inertia."
        )
    return LiquidTank(
        capacity, initial, _location(_required(element, "location")), specific_inertia
    )


def read_aircraft_parameters(model: AircraftXml) -> AircraftParameters:
    """Translate the declared XML subset without assigning engine or force laws."""
    root = model.aircraft.root
    balance = _required(root, "mass_balance")
    supported_mass = {
        "ixx",
        "iyy",
        "izz",
        "ixy",
        "ixz",
        "iyz",
        "emptywt",
        "location",
        "pointmass",
    }
    for element in balance:
        if element.tag not in supported_mass:
            raise UnsupportedModelError(
                f"Unsupported mass balance field <{element.tag}>."
            )
    cg_nodes = balance.findall("location[@name='CG']")
    if len(cg_nodes) != 1:
        raise ValueError("Aircraft mass balance requires exactly one CG location.")
    empty_mass = _value(balance, "emptywt", "LBS", "KG")
    if empty_mass <= 0:
        raise ValueError("Aircraft empty mass must be positive.")
    propulsion = _child(root, "propulsion")
    tanks = (
        ()
        if propulsion is None
        else tuple(_tank(node) for node in propulsion.findall("tank"))
    )
    return AircraftParameters(
        _geometry(_required(root, "metrics")),
        empty_mass,
        _location(cg_nodes[0]),
        _inertia(balance),
        tuple(_point_mass(node) for node in balance.findall("pointmass")),
        tanks,
    )
