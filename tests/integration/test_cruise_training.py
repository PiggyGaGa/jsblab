"""TST-426. User-run CPU PPO, automatic export evaluation and checkpoint play."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from jsblab.scripts.play import PlayConfig, run_play
from jsblab.scripts.train import TrainConfig, run_train


class CruiseTrainingTests(unittest.TestCase):
    def test_export_evaluation_and_checkpoint(self):
        task = "Jsblab-Cruise-C172P"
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
            run = Path(root) / "cruise"
        else:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            run = Path(temp.name) / "cruise"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "RANK": "0"}):
            run_train(task, cfg, run)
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
