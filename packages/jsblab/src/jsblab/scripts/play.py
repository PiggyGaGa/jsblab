# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Play a registered flight policy using mjlab's task and checkpoint workflow.

Headless rollout/reporting or optional native flight Viser (VIS-001, TST-374).
"""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro
from jsblab.envs import ManagerBasedRlEnv
from jsblab.rl import JsblabOnPolicyRunner, RslRlVecEnvWrapper
from jsblab.rl.policies import load_exported_policy
from jsblab.scripts._cli import maybe_print_top_level_help
from jsblab.tasks.registry import (
    list_tasks,
    load_baseline_policy_cfg,
    load_env_cfg,
    load_rl_cfg,
    load_runner_cls,
)
from jsblab.utils.os import get_wandb_checkpoint_path
from jsblab.utils.torch import configure_torch_backends, prepare_physics
from jsbsim_torch import PhysicsMode, PhysicsProfiler


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained", "baseline"] = "trained"
    checkpoint_file: str | None = None
    wandb_run_path: str | None = None
    wandb_checkpoint_name: str | None = None
    num_envs: int | None = None
    max_extra_envs: int | None = None
    """Maximum number of additional aircraft visible alongside the selected one."""
    device: str | None = None
    no_terminations: bool = False
    log_root: str = "logs/rsl_rl"
    # Flight headless/export acceptance needs a bounded rollout and JSON evidence.
    policy_file: str | None = None
    seed: int = 100
    steps: int | None = None
    """Session step budget. By default Viser runs until interrupted and headless runs 299 steps."""
    episode_length_s: float | None = None
    """Override the play task's episode limit in simulated seconds."""
    physics_mode: PhysicsMode = "auto"
    """Auto selects CUDA graph or compiled CPU physics, with startup fallback."""
    physics_profile_steps: int = 0
    """Record this many complete batched physics calls. Zero leaves profiling off."""
    physics_warmup_steps: int = 5
    """Skip this many control steps before collecting a physics profile."""
    output: str | None = None
    viewer: Literal["none", "viser"] = "none"


@torch.no_grad()
def run_play(task_id: str, cfg: PlayConfig):
    if cfg.steps is not None and cfg.steps < 1:
        raise ValueError("steps must be positive.")
    if cfg.physics_profile_steps < 0 or cfg.physics_warmup_steps < 0:
        raise ValueError("Physics profiling step counts must be nonnegative.")
    if cfg.physics_mode not in ("auto", "eager", "compiled", "cuda-graph"):
        raise ValueError("physics_mode must be auto, eager, compiled or cuda-graph.")
    if cfg.viewer not in ("none", "viser"):
        raise ValueError("viewer must be 'none' or 'viser'.")
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if cfg.physics_mode == "cuda-graph" and torch.device(device).type != "cuda":
        raise ValueError("CUDA graph playback requires a CUDA device.")
    env_cfg = load_env_cfg(task_id, play=True)
    if cfg.episode_length_s is not None:
        env_cfg.episode_length_s = cfg.episode_length_s
    agent_cfg = load_rl_cfg(task_id)
    env_cfg.seed = cfg.seed
    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.max_extra_envs is not None:
        env_cfg.viewer.max_extra_envs = cfg.max_extra_envs
    if cfg.no_terminations:
        env_cfg.terminations = {}
    if cfg.checkpoint_file is not None and cfg.policy_file is not None:
        raise ValueError("Select a checkpoint or an exported policy, not both.")
    if cfg.agent == "baseline" and any(
        value is not None
        for value in (cfg.checkpoint_file, cfg.policy_file, cfg.wandb_run_path)
    ):
        raise ValueError("A baseline policy is selected by task registration.")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env.task_id = task_id
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    try:
        trim = env.runtime.trim_result
        metadata = {"trim": trim.summary(env.runtime)} if trim is not None else {}
        metadata["episode_length_s"] = env_cfg.episode_length_s
        metadata["device"] = str(env.device)
        metadata["control_dt"] = env.step_dt
        metadata["clip_actions"] = agent_cfg.clip_actions
        metadata["terminations_enabled"] = not cfg.no_terminations
        metadata["policy_file"] = cfg.policy_file
        if cfg.agent == "trained":
            if cfg.policy_file is not None:
                policy = load_exported_policy(
                    cfg.policy_file,
                    task_id=task_id,
                    model_id=env.sim.model_id,
                    actor_groups=agent_cfg.obs_groups["actor"],
                    device=device,
                )
            else:
                if cfg.checkpoint_file is not None:
                    checkpoint = Path(cfg.checkpoint_file)
                elif cfg.wandb_run_path is not None:
                    checkpoint, _ = get_wandb_checkpoint_path(
                        (Path(cfg.log_root) / agent_cfg.experiment_name).resolve(),
                        Path(cfg.wandb_run_path),
                        cfg.wandb_checkpoint_name,
                    )
                else:
                    raise ValueError(
                        "Provide --checkpoint-file, --policy-file or --wandb-run-path."
                    )
                runner_cls = load_runner_cls(task_id) or JsblabOnPolicyRunner
                metadata["checkpoint_file"] = str(checkpoint)
                # Runner construction creates trainable tensors; only rollout uses inference mode.
                with torch.inference_mode(False):
                    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
                    runner.load(str(checkpoint), map_location=device)
                policy = runner.get_inference_policy(device=device)
        elif cfg.agent == "baseline":
            baseline_cfg = load_baseline_policy_cfg(task_id)
            if baseline_cfg is None:
                raise ValueError(f"Task {task_id!r} has no registered baseline policy.")
            policy = baseline_cfg.build(env)
            metadata["baseline_policy"] = asdict(baseline_cfg)
        elif cfg.agent == "zero":

            def policy(obs):
                return torch.zeros(
                    (env.num_envs, wrapped.num_actions),
                    device=env.device,
                    dtype=env.dtype,
                )
        else:

            def policy(obs):
                return torch.empty(
                    (env.num_envs, wrapped.num_actions),
                    device=env.device,
                    dtype=env.dtype,
                ).uniform_(-1, 1)

        metadata.update(prepare_physics(env.sim, env.scene.controls, cfg.physics_mode))
        if cfg.physics_profile_steps:
            env.sim.profiler = PhysicsProfiler(
                steps=cfg.physics_profile_steps, warmup_steps=cfg.physics_warmup_steps
            )
        if cfg.viewer == "viser":
            from jsblab.viewer import FlightViserViewer

            if cfg.agent != "trained":
                env.playback_policy_label = cfg.agent.capitalize()
            elif cfg.policy_file is not None:
                policy_path = Path(cfg.policy_file)
                env.playback_policy_label = (
                    f"Export: {policy_path.parent.parent.name}/{policy_path.name}"
                )
            else:
                env.playback_policy_label = (
                    f"Checkpoint: {checkpoint.parent.name}/{checkpoint.name}"
                )
            viewer = FlightViserViewer(wrapped, policy)
            try:
                viewer.run(num_steps=cfg.steps)
                result = {
                    **viewer.session_summary(),
                    **metadata,
                    "task_id": task_id,
                    "backend_model_id": env.sim.model_id,
                    "seed": cfg.seed,
                    "num_envs": env.num_envs,
                    "agent": cfg.agent,
                    "checkpoint_file": cfg.checkpoint_file,
                    "policy_file": cfg.policy_file,
                }
                if "evaluation" in env.recorder_manager:
                    result["session_metrics"] = env.recorder_manager.get_term(
                        "evaluation"
                    ).summary()
                text = json.dumps(result, indent=2, allow_nan=False) + "\n"
                if cfg.output is not None:
                    Path(cfg.output).write_text(text)
                print(text, end="")
                if result["last_error"]:
                    raise RuntimeError(result["last_error"])
                return result
            finally:
                # Also close a partially constructed scene if setup raises.
                viewer.close()

        observations = wrapped.get_observations()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        steps = cfg.steps if cfg.steps is not None else 299
        for _ in range(steps):
            actions = policy(observations)
            if not bool(torch.isfinite(actions).all()):
                raise ValueError("Policy returned nonfinite actions.")
            observations, reward, _, extras = wrapped.step(actions)
            totals += torch.stack(
                (
                    reward.sum(),
                    (extras["fault_codes"] != 0).sum(),
                    extras["termination_terms"]["observation_fault"].sum(),
                )
            )
        reward_sum, faulted, invalid = totals.tolist()
        result = {
            **metadata,
            "task_id": task_id,
            "agent": cfg.agent,
            "backend_model_id": env.sim.model_id,
            "num_envs": env.num_envs,
            "steps": steps,
            "seed": cfg.seed,
            "mean_reward": reward_sum / (steps * env.num_envs),
            "faulted_transitions": int(faulted),
            "observation_faults": int(invalid),
        }
        if env.sim.profiler is not None:
            result["physics_breakdown"] = env.sim.profiler.summary()
        if "evaluation" in env.recorder_manager:
            result["task_metrics"] = env.recorder_manager.get_term(
                "evaluation"
            ).summary()
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if cfg.output is not None:
            Path(cfg.output).write_text(text)
        print(text, end="")
        if faulted or invalid:
            raise RuntimeError(
                "Policy rollout reported simulation or observation faults."
            )
        return result
    finally:
        env.close()


def main():
    maybe_print_top_level_help("play")

    # Parse first argument to choose the task.
    # Import tasks to populate the registry.
    import jsblab.tasks

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=jsblab.TYRO_FLAGS,
    )

    # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
    agent_cfg = load_rl_cfg(chosen_task)

    args = tyro.cli(
        PlayConfig,
        args=remaining_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=jsblab.TYRO_FLAGS,
    )
    del remaining_args, agent_cfg

    run_play(chosen_task, args)


if __name__ == "__main__":
    main()
