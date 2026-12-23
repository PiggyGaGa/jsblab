"""Task registry system for managing environment registration and creation."""

from copy import deepcopy
from dataclasses import dataclass

from jsblab.envs import ManagerBasedRlEnvCfg
from jsblab.rl import RslRlBaseRunnerCfg
from jsblab.rl.policies import FlightPolicyCfg


@dataclass
class _TaskCfg:
    env_cfg: ManagerBasedRlEnvCfg
    play_env_cfg: ManagerBasedRlEnvCfg
    rl_cfg: RslRlBaseRunnerCfg
    runner_cls: type | None
    post_train_eval_steps: int
    baseline_policy_cfg: FlightPolicyCfg | None


# Private module-level registry: task_id -> task config.
_REGISTRY: dict[str, _TaskCfg] = {}


def register_jsblab_task(
    task_id: str,
    env_cfg: ManagerBasedRlEnvCfg,
    play_env_cfg: ManagerBasedRlEnvCfg,
    rl_cfg: RslRlBaseRunnerCfg,
    runner_cls: type | None = None,
    *,
    post_train_eval_steps: int = 0,
    baseline_policy_cfg: FlightPolicyCfg | None = None,
) -> None:
    """Register an environment task.

    Args:
      task_id: Unique task identifier (e.g., "Jsblab-Heading-C172P").
      env_cfg: Environment configuration used for training.
      play_env_cfg: Environment configuration in "play" mode.
      rl_cfg: RL runner configuration.
      runner_cls: Optional custom runner class. If None, uses OnPolicyRunner.
      post_train_eval_steps: Optional final headless rollout of the exported policy.
      baseline_policy_cfg: Optional classical policy for the same task action space.
    """
    if task_id in _REGISTRY:
        raise ValueError(f"Task '{task_id}' is already registered")
    if post_train_eval_steps < 0:
        raise ValueError("post_train_eval_steps must be nonnegative.")
    _REGISTRY[task_id] = _TaskCfg(
        env_cfg,
        play_env_cfg,
        rl_cfg,
        runner_cls,
        post_train_eval_steps,
        baseline_policy_cfg,
    )


def load_post_train_eval_steps(task_name: str) -> int:
    return _REGISTRY[task_name].post_train_eval_steps


def load_baseline_policy_cfg(task_name: str) -> FlightPolicyCfg | None:
    return deepcopy(_REGISTRY[task_name].baseline_policy_cfg)


def list_tasks() -> list[str]:
    """List all registered task IDs."""
    return sorted(_REGISTRY.keys())


def load_env_cfg(task_name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Load environment configuration for a task.

    Returns a deep copy to prevent mutation of the registered config.
    """
    return deepcopy(
        _REGISTRY[task_name].env_cfg if not play else _REGISTRY[task_name].play_env_cfg
    )


def load_rl_cfg(task_name: str) -> RslRlBaseRunnerCfg:
    """Load RL configuration for a task.

    Returns a deep copy to prevent mutation of the registered config.
    """
    return deepcopy(_REGISTRY[task_name].rl_cfg)


def load_runner_cls(task_name: str) -> type | None:
    """Load the runner class for a task.

    If None, the default OnPolicyRunner will be used.
    """
    return _REGISTRY[task_name].runner_cls
