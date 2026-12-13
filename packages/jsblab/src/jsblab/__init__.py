"""Batched flight environments; CLI conventions ported from mjlab (Apache-2.0)."""

import sys
import traceback
from importlib.metadata import entry_points
from pathlib import Path

import tyro

JSBLAB_SRC_PATH = Path(__file__).parent
TYRO_FLAGS = (
    tyro.conf.AvoidSubcommands,
    tyro.conf.FlagConversionOff,
    tyro.conf.UsePythonSyntaxForLiteralCollections,
)


def _import_registered_packages() -> None:
    for entry_point in entry_points().select(group="jsblab.tasks"):
        try:
            entry_point.load()
        except Exception:
            print(
                f"[WARN] Failed to load task package '{entry_point.name}':",
                file=sys.stderr,
            )
            traceback.print_exc(file=sys.stderr)


_import_registered_packages()
