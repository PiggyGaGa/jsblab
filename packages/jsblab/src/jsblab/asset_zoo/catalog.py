"""Registered XML sources use the existing backend loader and pinned checksums."""

import json
from functools import cache
from pathlib import Path

from jsbsim_torch.models import load_aircraft_xml

_ASSET_ROOT = Path(__file__).resolve().parent


@cache
def _catalog():
    return json.loads((_ASSET_ROOT / "aircraft_catalog.json").read_text())


def list_aircraft():
    return tuple(sorted(_catalog()["aircraft"]))


def load_aircraft(model_id, *, asset_root=None):
    record = _catalog()["aircraft"].get(model_id)
    if record is None:
        raise ValueError(
            f"Unknown aircraft {model_id!r}. Registered aircraft: {', '.join(list_aircraft())}."
        )
    root = _ASSET_ROOT if asset_root is None else Path(asset_root).resolve()
    model = load_aircraft_xml(record["xml"], asset_root=root)
    hashes = {
        path: digest
        for digest, path in (
            line.split("  ", 1)
            for line in (_ASSET_ROOT / "JSBSim-SHA256SUMS").read_text().splitlines()
        )
    }
    expected = {name: hashes[name] for name in (record["xml"], *record["dependencies"])}
    actual = {
        document.path.relative_to(root).as_posix(): document.sha256
        for document in (model.aircraft, *model.references.values())
    }
    if actual != expected:
        changed = sorted(
            name
            for name in expected.keys() | actual.keys()
            if expected.get(name) != actual.get(name)
        )
        raise ValueError(
            f"Aircraft {model_id!r} differs from the {_catalog()['source']} baseline: {', '.join(changed)}."
        )
    return model


def load_c172p_xml(asset_root):
    return load_aircraft("c172p", asset_root=asset_root)
