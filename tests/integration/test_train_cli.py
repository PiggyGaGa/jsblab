"""TST-359/362: actual mjlab typed CLI, registry copies and checkpoint resolver."""

import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import jsblab
import jsblab.tasks
import tyro
from jsblab.scripts import train
from jsblab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from jsblab.utils.os import get_checkpoint_path

TASK = "Jsblab-Heading-C172P"


class TrainCliTests(unittest.TestCase):
    def test_typed_cli_overrides_configuration_and_resume_flags(self):
        cfg = tyro.cli(
            train.TrainConfig,
            default=train.TrainConfig.from_task(TASK),
            config=jsblab.TYRO_FLAGS,
            args=[
                "--env.scene.num-envs",
                "8",
                "--agent.max-iterations",
                "2",
                "--agent.num-steps-per-env",
                "4",
                "--agent.seed",
                "7",
                "--agent.resume",
                "True",
                "--agent.load-run",
                "previous",
                "--agent.load-checkpoint",
                "model_2.pt",
                "--gpu-ids",
                "None",
            ],
        )
        self.assertEqual(cfg.env.scene.num_envs, 8)
        self.assertEqual(cfg.agent.max_iterations, 2)
        self.assertTrue(cfg.agent.resume)
        self.assertEqual(cfg.agent.load_checkpoint, "model_2.pt")
        self.assertIsNone(cfg.gpu_ids)
        other = load_env_cfg(TASK)
        self.assertEqual(other.scene.num_envs, 64)
        self.assertIn("Jsblab-Turn-C172P", list_tasks())
        self.assertEqual(load_rl_cfg(TASK).max_iterations, 300)
        for name in ("mjlab", "mujoco", "mujoco_warp", "warp", "gymnasium"):
            self.assertNotIn(name, sys.modules)

    def test_launch_uses_mjlab_experiment_timestamp_and_run_suffix(self):
        cfg = replace(
            train.TrainConfig.from_task(TASK), log_root="custom-logs", gpu_ids=None
        )
        cfg.agent.run_name = "trial1"
        with (
            patch.object(train, "datetime") as clock,
            patch.object(train, "run_train") as run,
            patch.dict("os.environ", {}, clear=True),
        ):
            clock.now.return_value = datetime(2030, 1, 2, 3, 4, 5)
            train.launch_training(TASK, cfg)
        self.assertEqual(
            run.call_args.args[2],
            Path("custom-logs/c172p_track/2030-01-02_03-04-05_trial1").resolve(),
        )

    def test_checkpoint_resolver_selects_latest_matching_run_and_iteration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, latest = root / "2030-01-01", root / "2030-01-02"
            first.mkdir()
            latest.mkdir()
            (first / "model_999.pt").touch()
            (latest / "model_2.pt").touch()
            (latest / "model_10.pt").touch()
            self.assertEqual(
                get_checkpoint_path(root, ".*", "model_.*.pt"), latest / "model_10.pt"
            )
            self.assertEqual(
                get_checkpoint_path(root, "2030-01-01", "model_.*.pt"),
                first / "model_999.pt",
            )
            with self.assertRaises(ValueError):
                get_checkpoint_path(root, "missing", ".*")
            cfg = train.TrainConfig.from_task(TASK)
            with (
                patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "", "RANK": "0"}),
                patch.object(train, "ManagerBasedRlEnv") as builder,
            ):
                with self.assertRaises(FileExistsError):
                    train.run_train(TASK, cfg, latest)
            builder.assert_not_called()
            self.assertTrue((latest / "model_10.pt").exists())


if __name__ == "__main__":
    unittest.main()
