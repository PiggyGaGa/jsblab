"""Select editable XML sources through the shared backend loader."""

import json
from functools import cache
from pathlib import Path

from .description import _read_description, load_aircraft_description

_ASSET_ROOT = Path(__file__).resolve().parent


@cache
def _catalog():
    return json.loads((_ASSET_ROOT / "aircraft_catalog.json").read_text())


def list_aircraft():
    return tuple(sorted(_catalog()["aircraft"]))


def load_aircraft_asset(model_id, *, asset_root=None):
    record = _catalog()["aircraft"].get(model_id)
    if record is None:
        raise ValueError(
            f"Unknown aircraft {model_id!r}. Registered aircraft: {', '.join(list_aircraft())}."
        )
    root = _ASSET_ROOT if asset_root is None else Path(asset_root).resolve(strict=True)
    descriptor = root / record["xml"]
    if asset_root is not None and not descriptor.exists():
        # Raw JSBSim asset roots predate the descriptor. Rebase the packaged
        # relative resource paths onto that root.
        return _read_description(_ASSET_ROOT / record["xml"], descriptor, root)
    return load_aircraft_description(descriptor, asset_root=root)


def load_aircraft(model_id, *, asset_root=None):
    return load_aircraft_asset(model_id, asset_root=asset_root).load_dynamics()


def load_c172p_xml(asset_root):
    return load_aircraft("c172p", asset_root=asset_root)
