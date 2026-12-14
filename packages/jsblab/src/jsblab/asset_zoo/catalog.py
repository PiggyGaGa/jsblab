"""Select editable XML sources through the shared backend loader."""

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
    return load_aircraft_xml(record["xml"], asset_root=root)


def load_c172p_xml(asset_root):
    return load_aircraft("c172p", asset_root=asset_root)
