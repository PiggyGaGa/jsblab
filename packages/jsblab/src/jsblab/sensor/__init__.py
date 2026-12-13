"""Shared sensor APIs with optional sensing bindings loaded on demand.

Preserve the copied mjlab implementations and public names while avoiding
MuJoCo/Warp imports when only the shared sensor base/configuration is needed.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from jsblab.sensor.sensor import Sensor as Sensor
from jsblab.sensor.sensor import SensorCfg as SensorCfg

if TYPE_CHECKING:
    from jsblab.sensor.builtin_sensor import BuiltinSensor as BuiltinSensor
    from jsblab.sensor.builtin_sensor import BuiltinSensorCfg as BuiltinSensorCfg
    from jsblab.sensor.builtin_sensor import ObjRef as ObjRef
    from jsblab.sensor.camera_sensor import CameraSensor as CameraSensor
    from jsblab.sensor.camera_sensor import CameraSensorCfg as CameraSensorCfg
    from jsblab.sensor.camera_sensor import CameraSensorData as CameraSensorData
    from jsblab.sensor.contact_sensor import ContactData as ContactData
    from jsblab.sensor.contact_sensor import ContactMatch as ContactMatch
    from jsblab.sensor.contact_sensor import ContactSensor as ContactSensor
    from jsblab.sensor.contact_sensor import ContactSensorCfg as ContactSensorCfg
    from jsblab.sensor.raycast_sensor import GridPatternCfg as GridPatternCfg
    from jsblab.sensor.raycast_sensor import (
        PinholeCameraPatternCfg as PinholeCameraPatternCfg,
    )
    from jsblab.sensor.raycast_sensor import RayCastData as RayCastData
    from jsblab.sensor.raycast_sensor import RayCastSensor as RayCastSensor
    from jsblab.sensor.raycast_sensor import RayCastSensorCfg as RayCastSensorCfg
    from jsblab.sensor.raycast_sensor import RingPatternCfg as RingPatternCfg
    from jsblab.sensor.sensor_context import SensorContext as SensorContext
    from jsblab.sensor.terrain_height_sensor import (
        TerrainHeightData as TerrainHeightData,
    )
    from jsblab.sensor.terrain_height_sensor import (
        TerrainHeightSensor as TerrainHeightSensor,
    )
    from jsblab.sensor.terrain_height_sensor import (
        TerrainHeightSensorCfg as TerrainHeightSensorCfg,
    )

_OPTIONAL_GROUPS = {
    "builtin_sensor": ("BuiltinSensor", "BuiltinSensorCfg", "ObjRef"),
    "camera_sensor": ("CameraSensor", "CameraSensorCfg", "CameraSensorData"),
    "contact_sensor": (
        "ContactData",
        "ContactMatch",
        "ContactSensor",
        "ContactSensorCfg",
    ),
    "raycast_sensor": (
        "GridPatternCfg",
        "PinholeCameraPatternCfg",
        "RayCastData",
        "RayCastSensor",
        "RayCastSensorCfg",
        "RingPatternCfg",
    ),
    "sensor_context": ("SensorContext",),
    "terrain_height_sensor": (
        "TerrainHeightData",
        "TerrainHeightSensor",
        "TerrainHeightSensorCfg",
    ),
}
_OPTIONAL_EXPORTS = {
    name: f"jsblab.sensor.{module}"
    for module, names in _OPTIONAL_GROUPS.items()
    for name in names
}

__all__ = ["Sensor", "SensorCfg", *_OPTIONAL_EXPORTS]


def __getattr__(name: str) -> Any:
    module = _OPTIONAL_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
