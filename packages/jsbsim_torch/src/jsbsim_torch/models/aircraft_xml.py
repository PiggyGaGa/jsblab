"""Read a JSBSim aircraft XML document and resolve its propulsion references."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from xml.etree import ElementTree as ET

from .expressions import UnsupportedModelError


@dataclass(frozen=True)
class XmlDocument:
    """A parsed source document with its file identity."""

    path: Path
    root: ET.Element
    sha256: str


@dataclass(frozen=True)
class AircraftXml:
    """The aircraft document and resolved files keyed by reference element.

    The root retains the original hierarchy. For example, the engine element
    keeps its fuel feeds and thruster mounting while the references expose the
    separate engine and thruster definitions.
    """

    aircraft: XmlDocument
    references: Mapping[ET.Element, XmlDocument]


def _asset_path(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"XML path {path} is outside asset root {root}.")
    return resolved


def _read_document(path: Path) -> XmlDocument:
    raw = path.read_bytes()
    try:
        element = ET.fromstring(raw)
    except ET.ParseError as error:
        raise ValueError(f"Invalid XML in {path}: {error}") from error
    return XmlDocument(path, element, hashlib.sha256(raw).hexdigest())


def _resolve_propulsion_reference(
    name: str, aircraft_dir: Path, asset_root: Path, tag: str
) -> Path:
    reference = Path(name.strip())
    if not reference.name or reference.is_absolute() or ".." in reference.parts:
        raise ValueError(f"Invalid <{tag}> file reference {name!r}.")
    if reference.suffix != ".xml":
        reference = reference.with_name(f"{reference.name}.xml")
    directories = [
        aircraft_dir / name for name in ("Engines", "engines", "Engine", "engine")
    ]
    directories.append(asset_root / "engine")
    for directory in directories:
        candidate = _asset_path(asset_root, directory / reference)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve <{tag}> XML {name!r} under {asset_root}.")


def load_aircraft_xml(path: str | Path, *, asset_root: str | Path) -> AircraftXml:
    """Read the airframe and external engine and thruster XML at build time.

    A relative aircraft path is interpreted from the asset root. Other file
    includes are outside this reader's supported subset and raise explicitly.
    This reader preserves model data for assembly and performs no simulation.
    """
    root = Path(asset_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Aircraft asset root is not a directory: {root}")
    aircraft_path = _asset_path(root, root / path)
    aircraft = _read_document(aircraft_path)
    if aircraft.root.tag != "fdm_config":
        raise ValueError(f"{aircraft_path} must have an <fdm_config> root.")

    supported = set(aircraft.root.findall("./propulsion/engine"))
    supported.update(aircraft.root.findall("./propulsion/engine/thruster"))
    references: dict[ET.Element, XmlDocument] = {}
    documents: dict[Path, XmlDocument] = {}
    for element in aircraft.root.iter():
        name = element.get("file")
        if name is None:
            continue
        if element not in supported:
            raise UnsupportedModelError(
                f"External <{element.tag}> file {name!r} is not supported in {aircraft_path}."
            )
        dependency = _resolve_propulsion_reference(
            name, aircraft_path.parent, root, element.tag
        )
        if dependency not in documents:
            document = _read_document(dependency)
            if any("file" in child.attrib for child in document.root.iter()):
                raise UnsupportedModelError(
                    f"Nested XML references are not supported in {dependency}."
                )
            documents[dependency] = document
        references[element] = documents[dependency]

    return AircraftXml(aircraft, MappingProxyType(references))
