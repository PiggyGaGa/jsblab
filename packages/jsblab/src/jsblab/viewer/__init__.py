"""Shared viewer APIs with optional rendering bindings loaded on demand.

Retain the existing mjlab-derived viewer implementations behind lazy exports.
Native flight usage does not install MuJoCo/Warp; shared APIs must not load them.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from jsblab.viewer.base import BaseViewer as BaseViewer
from jsblab.viewer.base import EnvProtocol as EnvProtocol
from jsblab.viewer.base import PolicyProtocol as PolicyProtocol
from jsblab.viewer.base import VerbosityLevel as VerbosityLevel
from jsblab.viewer.viewer_config import ViewerConfig as ViewerConfig

if TYPE_CHECKING:
    from jsblab.viewer.flight import FlightViserViewer as FlightViserViewer
    from jsblab.viewer.native import NativeMujocoViewer as NativeMujocoViewer
    from jsblab.viewer.offscreen_renderer import OffscreenRenderer as OffscreenRenderer
    from jsblab.viewer.viser import ViserPlayViewer as ViserPlayViewer

_OPTIONAL_EXPORTS = {
    "FlightViserViewer": "jsblab.viewer.flight",
    "NativeMujocoViewer": "jsblab.viewer.native",
    "OffscreenRenderer": "jsblab.viewer.offscreen_renderer",
    "ViserPlayViewer": "jsblab.viewer.viser",
}

__all__ = [
    "BaseViewer",
    "EnvProtocol",
    "PolicyProtocol",
    "VerbosityLevel",
    "ViewerConfig",
    *_OPTIONAL_EXPORTS,
]


def __getattr__(name: str) -> Any:
    module = _OPTIONAL_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
