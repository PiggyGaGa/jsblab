"""Policies share the batched observation-to-action interface used by play."""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


class FlightPolicy(Protocol):
    def __call__(self, observations: TensorDict) -> torch.Tensor: ...


@dataclass(frozen=True, kw_only=True)
class FlightPolicyCfg(ABC):
    """Build a policy for the registered task's raw action space."""

    @abstractmethod
    def build(self, env: "ManagerBasedRlEnv") -> FlightPolicy: ...


def load_exported_policy(
    path: str | Path,
    *,
    task_id: str,
    model_id: str,
    actor_groups: tuple[str, ...],
    device: str,
) -> FlightPolicy:
    """Keep the exported-policy identity check shared with future policy composition."""
    path = Path(path)
    record = json.loads((path.parent.parent / "run.json").read_text())
    if record["backend_model_id"] != model_id or record["task_id"] != task_id:
        raise ValueError(
            "Exported policy model or task differs from the selected flight task."
        )
    exported = torch.jit.load(str(path), map_location=device).eval()

    def policy(observations: TensorDict) -> torch.Tensor:
        return exported(
            torch.cat([observations[name] for name in actor_groups], dim=-1)
        )

    return policy
