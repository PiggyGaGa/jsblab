"""Read the fixed-pitch propulsion subset of JSBSim aircraft XML."""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree.ElementTree import Element

import torch

from ..dynamics.propeller import Propeller
from ..math.rotation import from_euler, to_matrix
from ..math.tables import Table1D
from ._jsbsim_values import (
    Vector3,
    _check_batch_size,
    _child,
    _location,
    _required,
    _triplet,
    _value,
)
from .aircraft_xml import AircraftXml
from .expressions import UnsupportedModelError, _numeric_rows

Curve = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class FixedPitchPropellerDefinition:
    """Mount and load data with lengths, angles, and inertia in SI."""

    diameter_m: float
    inertia_kg_m2: float
    location_frd_m: Vector3
    orientation_rad: Vector3
    spin: int
    p_factor_m: float
    thrust_coefficient: Curve
    power_coefficient: Curve
    thrust_mach: Curve | None
    power_mach: Curve | None

    def build_propeller(
        self,
        num_envs: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Propeller:
        """Replicate the mount over the batch and build its shared lookup tables."""
        _check_batch_size(num_envs)

        def batch(value: float) -> torch.Tensor:
            return torch.full((num_envs,), value, device=device, dtype=dtype)

        def table(curve: Curve) -> Table1D:
            rows, values = torch.tensor(curve, device=device, dtype=dtype).unbind(-1)
            return Table1D(rows, values)

        orientation = torch.tensor(self.orientation_rad, device=device, dtype=dtype)
        frame = to_matrix(from_euler(orientation)).expand(num_envs, -1, -1)
        location = torch.tensor(self.location_frd_m, device=device, dtype=dtype)
        return Propeller(
            batch(self.diameter_m),
            frame[..., 0],
            location.expand(num_envs, -1),
            batch(self.spin),
            batch(self.inertia_kg_m2),
            table(self.thrust_coefficient),
            table(self.power_coefficient),
            thrust_mach=None if self.thrust_mach is None else table(self.thrust_mach),
            power_mach=None if self.power_mach is None else table(self.power_mach),
            allow_signed_thrust=True,
            p_factor=batch(self.p_factor_m) if self.p_factor_m else None,
            disk_frame_body=frame if self.p_factor_m else None,
        )


def _curves(root: Element) -> dict[str, Curve]:
    curves: dict[str, Curve] = {}
    for table in root.findall("table"):
        name = table.get("name", "")
        if name not in {"C_THRUST", "C_POWER", "CT_MACH", "CP_MACH"}:
            raise UnsupportedModelError(f"Unsupported propeller table {name!r}.")
        if name in curves:
            raise ValueError(f"Duplicate propeller table {name!r}.")
        if table.get("type") != "internal" or len(table) != 1:
            raise UnsupportedModelError(
                f"Propeller table {name!r} must be an internal 1D table."
            )
        rows = _numeric_rows(_required(table, "tableData"))
        if any(len(row) != 2 for row in rows):
            raise UnsupportedModelError(
                f"Propeller table {name!r} requires two columns per row."
            )
        curves[name] = tuple((x, value) for x, value in rows)
    for name in ("C_THRUST", "C_POWER"):
        if name not in curves:
            raise ValueError(f"Missing required propeller table {name!r}.")
    return curves


def _read_propeller(root: Element, mount: Element) -> FixedPitchPropellerDefinition:
    supported = {
        "ixx",
        "diameter",
        "numblades",
        "minpitch",
        "maxpitch",
        "gearratio",
        "ct_factor",
        "cp_factor",
        "table",
    }
    for child in root:
        if child.tag not in supported:
            raise UnsupportedModelError(
                f"Unsupported fixed-pitch propeller field <{child.tag}>."
            )
    for child in mount:
        if child.tag not in {"location", "orient", "sense", "p_factor"}:
            raise UnsupportedModelError(
                f"Unsupported propeller mount field <{child.tag}>."
            )

    min_pitch = _value(root, "minpitch", "DEG", "RAD", default=0.0)
    max_pitch = _value(root, "maxpitch", "DEG", "RAD", default=0.0)
    if min_pitch != max_pitch:
        raise UnsupportedModelError("Variable propeller pitch is unsupported.")
    if _value(root, "gearratio", "1", "1", default=1.0) != 1.0:
        raise UnsupportedModelError(
            "Only a direct-drive propeller gear ratio of 1 is supported."
        )

    diameter = _value(root, "diameter", "FT", "M")
    inertia = _value(root, "ixx", "SLUG*FT2", "KG*M2")
    p_factor = _value(mount, "p_factor", "IN", "M", default=0.0)
    if diameter <= 0 or inertia <= 0 or p_factor < 0:
        raise ValueError(
            "Propeller diameter and inertia must be positive and P-factor nonnegative."
        )

    orient = _child(mount, "orient")
    orientation = (0.0, 0.0, 0.0) if orient is None else _triplet(orient, "RAD", "RAD")
    sense = _value(mount, "sense", "1", "1", default=1.0)
    ct_factor = _value(root, "ct_factor", "1", "1", default=1.0)
    cp_factor = _value(root, "cp_factor", "1", "1", default=1.0)
    curves = _curves(root)
    return FixedPitchPropellerDefinition(
        diameter_m=diameter,
        inertia_kg_m2=inertia,
        location_frd_m=_location(_required(mount, "location")),
        orientation_rad=orientation,
        spin=1 if sense >= 0 else -1,
        p_factor_m=p_factor,
        thrust_coefficient=tuple(
            (x, value * ct_factor) for x, value in curves["C_THRUST"]
        ),
        power_coefficient=tuple(
            (x, value * cp_factor) for x, value in curves["C_POWER"]
        ),
        thrust_mach=curves.get("CT_MACH"),
        power_mach=curves.get("CP_MACH"),
    )


def read_fixed_pitch_propellers(
    model: AircraftXml,
) -> tuple[FixedPitchPropellerDefinition, ...]:
    """Read one external fixed-pitch propeller per engine, in XML order."""
    definitions = []
    for engine in model.aircraft.root.findall("propulsion/engine"):
        mount = _required(engine, "thruster")
        document = model.references.get(mount)
        if document is None or document.root.tag != "propeller":
            raise UnsupportedModelError(
                "Each engine must reference an external <propeller>."
            )
        definitions.append(_read_propeller(document.root, mount))
    return tuple(definitions)
