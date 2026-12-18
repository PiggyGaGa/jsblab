"""Aircraft resource descriptors shared by physics and rendering consumers."""

import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from jsbsim_torch.models import load_aircraft_xml


@dataclass(frozen=True)
class VisualMesh:
    path: Path
    origin_frd_m: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]
    scale: float
    excluded_nodes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AircraftAsset:
    asset_root: Path
    dynamics_path: Path
    visual: VisualMesh | None

    def load_dynamics(self):
        return load_aircraft_xml(self.dynamics_path, asset_root=self.asset_root)


def _relative_path(root: Path, base: Path, name: str) -> Path:
    path = Path(name)
    if not name.strip() or path.is_absolute():
        raise ValueError("Aircraft resource paths must be relative.")
    resolved = (base / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Aircraft resource {name!r} is outside asset root {root}.")
    return resolved


def _vector(text: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in text.split())
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("Visual origin requires three finite numbers.")
    return values[0], values[1], values[2]


def _read_description(source: Path, destination: Path, root: Path) -> AircraftAsset:
    description = ET.parse(source).getroot()
    if description.tag != "aircraft" or description.attrib != {"version": "1"}:
        raise ValueError(f'{source} requires an <aircraft version="1"> root.')
    dynamics = description.findall("jsbsim")
    visuals = description.findall("visual")
    if (
        len(dynamics) != 1
        or len(visuals) > 1
        or len(description) != len(dynamics) + len(visuals)
    ):
        raise ValueError(
            "An aircraft description requires one jsbsim and at most one visual."
        )
    dynamics_node = dynamics[0]
    if set(dynamics_node.attrib) != {"file"} or len(dynamics_node):
        raise ValueError("The jsbsim element requires a file reference.")
    base = destination.parent
    dynamics_path = _relative_path(root, base, dynamics_node.attrib["file"])
    visual = None
    if visuals:
        node = visuals[0]
        origin = node.findall("origin")
        geometry = node.findall("geometry")
        if (
            node.attrib
            or len(origin) > 1
            or len(geometry) != 1
            or len(node) != len(origin) + 1
        ):
            raise ValueError("A visual requires geometry and an optional origin.")
        if geometry[0].attrib or len(geometry[0]) != 1 or geometry[0][0].tag != "mesh":
            raise ValueError("Visual geometry requires one mesh.")
        mesh = geometry[0][0]
        if "file" not in mesh.attrib or set(mesh.attrib) - {"file", "scale"}:
            raise ValueError(
                "A visual mesh requires file and optional scale attributes."
            )
        excluded = []
        for child in mesh:
            if child.tag != "exclude" or set(child.attrib) != {"node"} or len(child):
                raise ValueError(
                    "Mesh exclusions require an exclude element with a node name."
                )
            name = child.attrib["node"].strip()
            if not name or name in excluded:
                raise ValueError(
                    "Excluded mesh nodes must have distinct nonempty names."
                )
            excluded.append(name)
        scale = float(mesh.get("scale", "1"))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Visual mesh scale must be positive and finite.")
        if origin and (set(origin[0].attrib) - {"xyz", "rpy"} or len(origin[0])):
            raise ValueError("Visual origin accepts xyz and rpy attributes.")
        attributes = origin[0].attrib if origin else {}
        visual = VisualMesh(
            path=_relative_path(root, base, mesh.attrib["file"]),
            origin_frd_m=_vector(attributes.get("xyz", "0 0 0")),
            rpy_rad=_vector(attributes.get("rpy", "0 0 0")),
            scale=scale,
            excluded_nodes=tuple(excluded),
        )
    return AircraftAsset(root, dynamics_path, visual)


def load_aircraft_description(
    path: str | Path, *, asset_root: str | Path
) -> AircraftAsset:
    """Resolve a descriptor and its resource paths from a caller-owned asset root."""
    root = Path(asset_root).resolve(strict=True)
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Aircraft description {path} is outside asset root {root}.")
    return _read_description(path, path, root)
