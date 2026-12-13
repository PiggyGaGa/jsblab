"""Useful methods for MDP rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from jsblab.envs.manager_based_rl_env import ManagerBasedRlEnv


def is_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reward for being alive."""
    return (~env.termination_manager.terminated).float()


def is_terminated(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.termination_manager.terminated.float()


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel.

    Operates on raw policy output (before per-term scale/offset).
    """
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
    )


def action_acc_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize the acceleration of the actions using L2 squared kernel.

    Operates on raw policy output (before per-term scale/offset).
    """
    action_acc = (
        env.action_manager.action
        - 2 * env.action_manager.prev_action
        + env.action_manager.prev_prev_action
    )
    return torch.sum(torch.square(action_acc), dim=1)
