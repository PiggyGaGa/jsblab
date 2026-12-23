# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Train registered flight tasks using mjlab's configuration and runner workflow."""

import importlib.metadata
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch
import tyro
from jsblab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from jsblab.rl import JsblabOnPolicyRunner, RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from jsblab.scripts._cli import maybe_print_top_level_help
from jsblab.tasks.registry import (
    list_tasks,
    load_env_cfg,
    load_post_train_eval_steps,
    load_rl_cfg,
    load_runner_cls,
)
from jsblab.utils.gpu import select_gpus
from jsblab.utils.os import dump_yaml, get_checkpoint_path, get_wandb_checkpoint_path
from jsblab.utils.torch import configure_torch_backends, prepare_physics
from jsblab.utils.wandb import add_wandb_tags
from jsbsim_torch import PhysicsMode


@dataclass(frozen=True)
class TrainConfig:
    env: ManagerBasedRlEnvCfg
    agent: RslRlBaseRunnerCfg
    log_root: str = "logs/rsl_rl"
    torchrunx_log_dir: str | None = None
    wandb_run_path: str | None = None
    wandb_checkpoint_name: str | None = None
    gpu_ids: list[int] | Literal["all"] | None = field(default_factory=lambda: [0])
    physics_mode: PhysicsMode = "auto"
    """Auto selects CUDA graph or compiled CPU physics, with startup fallback."""
    post_train_eval_steps: int = 0
    """Headless exported-policy steps after training. Zero skips the rollout."""
    eval_seed: int = 100

    @staticmethod
    def from_task(task_id: str) -> "TrainConfig":
        return TrainConfig(
            env=load_env_cfg(task_id),
            agent=load_rl_cfg(task_id),
            post_train_eval_steps=load_post_train_eval_steps(task_id),
        )


def run_train(task_id: str, cfg: TrainConfig, log_dir: Path) -> None:
    if cfg.post_train_eval_steps < 0:
        raise ValueError("post_train_eval_steps must be nonnegative.")
    if cfg.physics_mode not in ("auto", "eager", "compiled", "cuda-graph"):
        raise ValueError("physics_mode must be auto, eager, compiled or cuda-graph.")
    if cfg.env.episode_length_s is None:
        raise ValueError("Training requires a finite episode_length_s.")
    configure_torch_backends()
    rank = int(os.environ.get("RANK", "0"))
    device = (
        f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        if os.environ.get("CUDA_VISIBLE_DEVICES", "")
        else "cpu"
    )
    if cfg.physics_mode == "cuda-graph" and not device.startswith("cuda"):
        raise ValueError("CUDA graph training requires a CUDA device.")
    cfg.agent.seed += rank
    cfg.env.seed = cfg.agent.seed
    log_root_path = log_dir.parent
    resume_path = None
    if cfg.agent.resume:
        if cfg.wandb_run_path is not None:
            resume_path, _ = get_wandb_checkpoint_path(
                log_root_path, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
            )
        else:
            resume_path = get_checkpoint_path(
                log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint
            )
    if rank == 0:
        log_dir.mkdir(parents=True, exist_ok=False)
        print(f"[INFO] Logging experiment in directory: {log_dir}", flush=True)
    env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    env.task_id = task_id
    wrapped = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)
    agent_cfg = asdict(cfg.agent)
    if rank == 0:
        dump_yaml(log_dir / "params" / "env.yaml", asdict(cfg.env))
        dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)
        record = {
            "format": "jsblab-run/v2",
            "task_id": task_id,
            "backend_model_id": env.sim.model_id,
            "recovery": "training-state",
            "device": device,
            "physics_mode_requested": cfg.physics_mode,
            "seed": cfg.env.seed,
            "post_train_eval_steps": cfg.post_train_eval_steps,
            "eval_seed": cfg.eval_seed,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "jsbsim-torch", "jsblab", "rsl-rl-lib", "tyro")
            },
        }
        if env.runtime.trim_result is not None:
            record["trim"] = env.runtime.trim_result.summary(env.runtime)
        (log_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    runner_cls = load_runner_cls(task_id) or JsblabOnPolicyRunner
    runner = runner_cls(wrapped, agent_cfg, str(log_dir), device)
    runner.add_git_repo_to_log(__file__)
    if resume_path is not None:
        print(f"[INFO] Loading checkpoint: {resume_path}")
        runner.load(str(resume_path), map_location=device)
    add_wandb_tags(cfg.agent.wandb_tags)
    try:
        if resume_path is None and cfg.agent.initial_observation_std:
            runner.initialize_observation_normalization(
                cfg.agent.initial_observation_std
            )
            if rank == 0:
                record["initial_observation_std"] = cfg.agent.initial_observation_std
        # rsl-rl collects every rollout under inference_mode.
        with torch.inference_mode():
            physics = prepare_physics(
                env.sim,
                env.scene.controls,
                cfg.physics_mode,
                prefix=f"[INFO] Rank {rank}: ",
            )
        if rank == 0:
            record.update(physics)
            (log_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        runner.learn(
            num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
        )
        if rank == 0:
            runner.export_policy_to_jit(str(log_dir / "exported"))
    finally:
        env.close()
    if rank == 0 and cfg.post_train_eval_steps:
        from jsblab.scripts.play import PlayConfig, run_play

        run_play(
            task_id,
            PlayConfig(
                agent="trained",
                policy_file=str(log_dir / "exported" / "policy.pt"),
                steps=cfg.post_train_eval_steps,
                seed=cfg.eval_seed,
                device=device,
                physics_mode=cfg.physics_mode,
                output=str(log_dir / "evaluation.json"),
            ),
        )


def launch_training(task_id: str, args: TrainConfig | None = None):
    args = args or TrainConfig.from_task(task_id)

    # Create log directory once before launching workers.
    log_root_path = (Path(args.log_root) / args.agent.experiment_name).resolve()
    log_dir_name = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    if args.agent.run_name:
        log_dir_name += f"_{args.agent.run_name}"
    log_dir = log_root_path / log_dir_name

    # Select GPUs based on CUDA_VISIBLE_DEVICES and user specification.
    selected_gpus, num_gpus = select_gpus(args.gpu_ids)

    # Set environment variables for all modes.
    if selected_gpus is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, selected_gpus))

    if num_gpus <= 1:
        # CPU or single GPU: run directly without torchrunx.
        run_train(task_id, args, log_dir)
    else:
        # Multi-GPU: use torchrunx.
        import torchrunx

        # torchrunx redirects stdout to logging.
        logging.basicConfig(level=logging.INFO)

        # Configure torchrunx logging directory.
        # Priority: 1) existing env var, 2) user flag, 3) default to {log_dir}/torchrunx.
        if "TORCHRUNX_LOG_DIR" not in os.environ:
            if args.torchrunx_log_dir is not None:
                # User specified a value via flag (could be "" to disable).
                os.environ["TORCHRUNX_LOG_DIR"] = args.torchrunx_log_dir
            else:
                # Default: put logs in training directory.
                os.environ["TORCHRUNX_LOG_DIR"] = str(log_dir / "torchrunx")

        print(f"[INFO] Launching training with {num_gpus} GPUs", flush=True)
        torchrunx.Launcher(
            hostnames=["localhost"],
            workers_per_host=num_gpus,
            backend=None,  # Let rsl_rl handle process group initialization.
            copy_env_vars=torchrunx.DEFAULT_ENV_VARS_FOR_COPY,
        ).run(run_train, task_id, args, log_dir)


def main():
    maybe_print_top_level_help("train")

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

    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(chosen_task),
        prog=sys.argv[0] + f" {chosen_task}",
        config=jsblab.TYRO_FLAGS,
    )
    del remaining_args

    launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
    main()
