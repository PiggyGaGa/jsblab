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
from jsblab.scripts._cli import maybe_print_top_level_help
from jsblab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from jsblab.utils.os import get_wandb_checkpoint_path
from jsblab.utils.torch import configure_torch_backends


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    checkpoint_file: str | None = None
    wandb_run_path: str | None = None
    wandb_checkpoint_name: str | None = None
    num_envs: int | None = None
    device: str | None = None
    no_terminations: bool = False
    log_root: str = "logs/rsl_rl"
    # Flight headless/export acceptance needs a bounded rollout and JSON evidence.
    policy_file: str | None = None
    seed: int = 100
    steps: int = 299
    output: str | None = None
    viewer: Literal["none", "viser"] = "none"


@torch.no_grad()
def run_play(task_id: str, cfg: PlayConfig):
    if cfg.steps < 1:
        raise ValueError("steps must be positive.")
    if cfg.viewer not in ("none", "viser"):
        raise ValueError("viewer must be 'none' or 'viser'.")
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)
    env_cfg.seed = cfg.seed
    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.no_terminations:
        env_cfg.terminations = {}
    if cfg.checkpoint_file is not None and cfg.policy_file is not None:
        raise ValueError("Select a checkpoint or an exported policy, not both.")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env.task_id = task_id
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    try:
        trim = env.runtime.trim_result
        metadata = {"trim": trim.summary(env.runtime)} if trim is not None else {}
        if cfg.agent == "trained":
            if cfg.policy_file is not None:
                policy_path = Path(cfg.policy_file)
                record = json.loads(
                    (policy_path.parent.parent / "run.json").read_text()
                )
                if (
                    record["backend_model_id"] != env.sim.model_id
                    or record["task_id"] != task_id
                ):
                    raise ValueError(
                        "Exported policy model or task differs from the selected flight task."
                    )
                exported = torch.jit.load(str(policy_path), map_location=device).eval()

                def policy(obs):
                    return exported(
                        torch.cat(
                            [obs[name] for name in agent_cfg.obs_groups["actor"]],
                            dim=-1,
                        )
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
                # Runner construction creates trainable tensors; only rollout uses inference mode.
                with torch.inference_mode(False):
                    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
                    runner.load(str(checkpoint), map_location=device)
                policy = runner.get_inference_policy(device=device)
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
        for _ in range(cfg.steps):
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
            "steps": cfg.steps,
            "seed": cfg.seed,
            "mean_reward": reward_sum / (cfg.steps * env.num_envs),
            "faulted_transitions": int(faulted),
            "observation_faults": int(invalid),
        }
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
