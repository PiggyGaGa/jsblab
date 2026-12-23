"""TST-426. User-run CPU PPO, automatic export evaluation and checkpoint play."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from jsblab.rl.runner import JsblabOnPolicyRunner
from jsblab.scripts.play import PlayConfig, run_play
from jsblab.scripts.train import TrainConfig, run_train


class CruiseTrainingTests(unittest.TestCase):
    def test_export_evaluation_and_checkpoint(self):
        self.check_export_evaluation_and_checkpoint("Jsblab-Cruise-C172P", "cruise")

    def test_control_export_evaluation_and_checkpoint(self):
        self.check_export_evaluation_and_checkpoint("Jsblab-Control-C172P", "control")

    def test_joint_cruise_export_evaluation_and_checkpoint(self):
        self.check_export_evaluation_and_checkpoint(
            "Jsblab-Cruise-Joint-C172P", "joint-cruise"
        )

    def check_export_evaluation_and_checkpoint(self, task, run_name):
        cfg = replace(
            TrainConfig.from_task(task),
            gpu_ids=None,
            post_train_eval_steps=4,
            physics_mode="eager",
        )
        cfg.env.scene.num_envs = 4
        cfg.agent.num_steps_per_env = 4
        cfg.agent.max_iterations = 1
        root = os.environ.get("JSBLAB_VERIFY_DIR")
        if root:
            run = Path(root) / run_name
        else:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            run = Path(temp.name) / run_name
        seeded = []
        initialize = JsblabOnPolicyRunner.initialize_observation_normalization

        def check_prior(runner, group_std):
            initialize(runner, group_std)
            obs = runner.env.get_observations()["actor"]
            prior = obs.new_tensor(group_std["actor"])
            mean = obs.mean(0)
            std = (obs.var(0, unbiased=False) + prior.square()).sqrt()
            for model in (runner.alg.actor, runner.alg.critic):
                torch.testing.assert_close(model.obs_normalizer.mean, mean)
                torch.testing.assert_close(
                    model.obs_normalizer.std, std, rtol=1e-4, atol=1e-5
                )
            seeded.append(True)

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "RANK": "0"}),
            patch.object(
                JsblabOnPolicyRunner,
                "initialize_observation_normalization",
                check_prior,
            ),
        ):
            run_train(task, cfg, run)
        self.assertEqual(len(seeded), int(bool(cfg.agent.initial_observation_std)))
        if cfg.agent.initial_observation_std:
            record = json.loads((run / "run.json").read_text())
            self.assertEqual(
                record["initial_observation_std"],
                {
                    name: list(values)
                    for name, values in cfg.agent.initial_observation_std.items()
                },
            )
        report = json.loads((run / "evaluation.json").read_text())
        self.assertEqual(report["steps"], 4)
        self.assertEqual(report["seed"], cfg.eval_seed)
        self.assertIsNone(report["episode_length_s"])
        metrics = report["task_metrics"]["tracking"]
        self.assertEqual(metrics["samples"], 4 * report["num_envs"])
        self.assertIsNone(metrics["fraction_of_rows_with_sustained_hold"])
        replay = run_play(
            task,
            PlayConfig(
                checkpoint_file=str(run / "model_0.pt"),
                device="cpu",
                physics_mode="eager",
                steps=4,
                seed=cfg.eval_seed,
                output=str(run / "checkpoint-evaluation.json"),
            ),
        )
        for name, channel in metrics["channels"].items():
            actual = replay["task_metrics"]["tracking"]["channels"][name]
            self.assertAlmostEqual(actual["mae"], channel["mae"], delta=0.01)
