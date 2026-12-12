"""Configuration for flight task terms and observation groups."""

from .action_manager import ActionTermCfg
from .event_manager import EventTermCfg, ResetContext
from .observation_manager import ObservationGroupCfg, ObservationTermCfg
from .reward_manager import RewardTermCfg
from .termination_manager import TerminationTermCfg

__all__ = [
    "ActionTermCfg",
    "EventTermCfg",
    "ObservationGroupCfg",
    "ObservationTermCfg",
    "ResetContext",
    "RewardTermCfg",
    "TerminationTermCfg",
]
