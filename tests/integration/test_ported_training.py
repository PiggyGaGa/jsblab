"""TST-363: user-run real PPO logging, checkpoint, export, resume and play."""

import json
import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from jsblab.envs import ManagerBasedRlEnv
from jsblab.rl import JsblabOnPolicyRunner, RslRlVecEnvWrapper
from jsblab.scripts.play import PlayConfig, run_play
from jsblab.scripts.train import TrainConfig, run_train
from jsblab.utils.os import get_checkpoint_path

TASK = "Jsblab-Heading-C172P"


class PortedTrainingTests(unittest.TestCase):
    def test_real_ppo_logs_periodic_saves_exports_and_continues(self):
        evidence = os.environ.get("JSBLAB_VERIFY_DIR")
        if evidence:
            root = Path(tempfile.mkdtemp(prefix="training-", dir=evidence))
        else:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            root = Path(temporary.name)
        cfg = replace(TrainConfig.from_task(TASK), gpu_ids=None, physics_mode="eager")
        cfg.env.scene.num_envs = 4
        cfg.agent.max_iterations = 2
        cfg.agent.num_steps_per_env = 4
        cfg.agent.save_interval = 1
        changed = []
        real_learn = JsblabOnPolicyRunner.learn

        def record_update(runner, *args, **kwargs):
            actor = runner.alg.get_policy()
            before = [item.detach().clone() for item in actor.parameters()]
            result = real_learn(runner, *args, **kwargs)
            self.assertIsNotNone(runner.logger.writer)
            changed.append(
                max(
                    (old - new).abs().max().item()
                    for old, new in zip(before, actor.parameters(), strict=True)
                )
            )
            return result

        group = root / cfg.agent.experiment_name
        source = group / "2030-01-01_00-00-00"
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "RANK": "0"}),
            patch.object(JsblabOnPolicyRunner, "learn", record_update),
        ):
            run_train(TASK, cfg, source)
        self.assertGreater(changed[0], 0.0)
        checkpoint = get_checkpoint_path(group, source.name, "model_.*.pt")
        self.assertTrue((source / "model_0.pt").is_file())
        self.assertTrue((source / "model_1.pt").is_file())
        self.assertTrue(any(source.rglob("events.out.tfevents.*")))
        self.assertTrue((source / "params/env.yaml").is_file())
        self.assertTrue((source / "params/agent.yaml").is_file())
        self.assertTrue((source / "exported/policy.pt").is_file())
        wrapped = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg.env, "cpu"))
        wrapped.unwrapped.task_id = TASK
        runner = JsblabOnPolicyRunner(wrapped, asdict(cfg.agent), device="cpu")
        runner.load(str(checkpoint), map_location="cpu")
        probe = wrapped.get_observations()
        exported = torch.jit.load(str(source / "exported/policy.pt")).eval()
        with torch.inference_mode():
            expected = runner.get_inference_policy()(probe)
            actual = exported(probe["actor"])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        wrapped.close()
        options = {
            "num_envs": 4,
            "steps": 8,
            "device": "cpu",
            "seed": 100,
            "physics_mode": "eager",
        }
        regular = run_play(TASK, PlayConfig(checkpoint_file=str(checkpoint), **options))
        exported_result = run_play(
            TASK, PlayConfig(policy_file=str(source / "exported/policy.pt"), **options)
        )
        self.assertAlmostEqual(
            regular["mean_reward"], exported_result["mean_reward"], places=5
        )
        self.assertEqual(regular["faulted_transitions"], 0)
        with self.assertRaisesRegex(ValueError, "task_id"):
            run_play(
                "Jsblab-Turn-C172P",
                PlayConfig(checkpoint_file=str(checkpoint), **options),
            )
        cfg.agent.resume = True
        cfg.agent.load_run = source.name
        cfg.agent.max_iterations = 1
        resumed = group / "2030-01-02_00-00-00"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "RANK": "0"}):
            run_train(TASK, cfg, resumed)
        old = torch.load(checkpoint, map_location="cpu", weights_only=False)
        new_path = get_checkpoint_path(group, resumed.name, "model_.*.pt")
        new = torch.load(new_path, map_location="cpu", weights_only=False)
        self.assertEqual(new["iter"], old["iter"] + 1)
        self.assertEqual(
            new["infos"]["env_state"]["common_step_counter"],
            old["infos"]["env_state"]["common_step_counter"] + 4,
        )
        summary = {
            "actor_max_change": changed[0],
            "max_export_error": (actual - expected).abs().max().item(),
            "source_iteration": old["iter"],
            "resumed_iteration": new["iter"],
            "checkpoint_evaluation": regular,
            "export_evaluation": exported_result,
        }
        (root / "training-verification.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(f"Training evidence: {root}", flush=True)


if __name__ == "__main__":
    unittest.main()
