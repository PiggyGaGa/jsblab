"""JSBSim-specific replacement for mjlab's MuJoCo simulation configuration."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class SimulationCfg:
    dt: float = 1 / 60
    dtype: Literal["float32", "float64"] = "float32"
