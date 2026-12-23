"""TST-446–448: feedback policy and shared control-task evaluation contracts."""

import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from check_tracking_reports import compare_tracking
from jsblab.envs import ManagerBasedRlEnv
from jsblab.rl.feedback_policy import (
    CascadedFlightPolicy,
    CascadedFlightPolicyCfg,
    FeedbackObservationCfg,
)
from jsblab.rl.runner import observation_normalization_samples
from jsblab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from jsblab.scripts.play import PlayConfig, run_play
from jsblab.tasks.basic_control.mdp.rewards import joint_tracking
from jsblab.tasks.basic_control.mdp.terminations import flight_envelope
from jsblab.tasks.registry import load_baseline_policy_cfg, load_env_cfg, load_rl_cfg
from jsbsim_torch.math.rotation import to_euler
from tensordict import TensorDict

TASK = "Jsblab-Control-C172P"


class FlightControlTests(unittest.TestCase):
    def test_joint_reward_and_flight_envelope(self):
        obs = torch.zeros(5, 13)
        obs[:, 0] = 5000.0
        obs[:, 11] = 50.0
        obs[1, 9] = 0.1
        obs[2, 10] = 10.0
        obs[3, 0] = 2499.0
        obs[4, 2] = math.radians(66.0)
        term = SimpleNamespace(flight_sample=lambda: obs)
        env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: term))
        score = joint_tracking(env, "control", (9, 10, 12), (0.05, 5.0, 3.0))
        torch.testing.assert_close(score, torch.tensor([1.0, 1 / 3, 1 / 3, 1.0, 1.0]))
        failure = flight_envelope(
            env, "control", (2500, 10000), (30, 80), math.radians(65), math.radians(35)
        )
        self.assertEqual(failure.tolist(), [False, False, False, True, True])

    def test_normalization_prior_preserves_reset_mean_and_adds_variance(self):
        obs = TensorDict(
            {
                "actor": torch.tensor([[4900.0, 0.0], [5100.0, 0.0]]),
                "other": torch.ones(2, 1),
            },
            batch_size=[2],
        )
        original = obs.clone()
        std = (1000.0, 0.5)
        samples = observation_normalization_samples(obs, {"actor": std})
        self.assertEqual(samples.batch_size, torch.Size([4]))
        torch.testing.assert_close(samples["actor"].mean(0), obs["actor"].mean(0))
        torch.testing.assert_close(
            samples["actor"].var(0, unbiased=False),
            obs["actor"].var(0, unbiased=False) + torch.tensor(std).square(),
        )
        torch.testing.assert_close(obs["actor"], original["actor"])
        torch.testing.assert_close(samples["other"], torch.ones(4, 1))
        for bad in ({"actor": (1.0,)}, {"actor": (1.0, 0.0)}, {"missing": (1.0,)}):
            with self.assertRaises(ValueError):
                observation_normalization_samples(obs, bad)

    def test_conditioned_control_presets_and_action_rate_bound(self):
        cruise = load_env_cfg("Jsblab-Cruise-C172P")
        joint = load_env_cfg("Jsblab-Cruise-Joint-C172P")
        self.assertNotIn("joint_tracking", cruise.rewards)
        self.assertNotIn("flight_envelope", cruise.terminations)
        self.assertEqual(joint.rewards["joint_tracking"].weight, 0.35)
        self.assertAlmostEqual(
            sum(term.weight for term in joint.rewards.values() if term.weight > 0), 1.0
        )
        self.assertIn("altitude_limit", joint.terminations)
        self.assertIn("flight_envelope", joint.terminations)
        self.assertIsNone(
            load_env_cfg("Jsblab-Cruise-Joint-C172P", play=True).episode_length_s
        )
        for task, width in ((TASK, 13), ("Jsblab-Cruise-Joint-C172P", 15)):
            rl = load_rl_cfg(task)
            self.assertEqual(len(rl.initial_observation_std["actor"]), width)
            self.assertEqual(rl.clip_actions, 1.0)
            self.assertAlmostEqual(rl.actor.distribution_cfg["init_std"], 0.1)
        cfg = load_env_cfg(TASK)
        cfg.scene.num_envs = 2
        cfg.seed = 100
        wrapped = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, "cpu"), clip_actions=1.0)
        self.addCleanup(wrapped.close)
        _, _, _, extras = wrapped.step(torch.full((2, 4), 100.0))
        torch.testing.assert_close(extras["raw_actions"], torch.ones(2, 4))
        self.assertTrue(
            bool((extras["reward_terms"]["action_rate"] >= -0.160001).all())
        )

    def test_feedback_direction_and_action_order(self):
        cfg = CascadedFlightPolicyCfg(
            observations=FeedbackObservationCfg(speed_error_m_s=12),
            vertical_mode="pitch",
            throttle="throttle",
        )
        policy = CascadedFlightPolicy(cfg, torch.zeros(2), [0, 1, 2, 3])
        obs = torch.zeros(2, 13)
        obs[:, 3] = 160
        obs[:, 9] = torch.tensor([-0.05, 0.05])
        obs[:, 10] = torch.tensor([-20.0, 20.0])
        obs[:, 12] = torch.tensor([-3.0, 3.0])
        actions = policy({"actor": obs})
        self.assertGreater(actions[0, 0], 0)
        self.assertLess(actions[0, 1], 0)
        self.assertGreater(actions[0, 3], 0)
        torch.testing.assert_close(actions[0], -actions[1])
        reordered = CascadedFlightPolicy(cfg, torch.zeros(2), [3, 0, 1, 2])
        torch.testing.assert_close(reordered({"actor": obs}), actions[:, [3, 0, 1, 2]])
        self.assertTrue(bool((actions.abs() <= 1).all()))

    def test_control_task_partial_reset_and_terminal_evaluation(self):
        cfg = load_env_cfg(TASK, play=True)
        self.assertIsNone(cfg.episode_length_s)
        self.assertEqual(load_env_cfg(TASK).episode_length_s, 60.0)
        cfg.scene.num_envs = 2
        cfg.seed = 100
        cfg.episode_length_s = 0.4
        env = ManagerBasedRlEnv(cfg, "cpu")
        self.addCleanup(env.close)
        obs, _ = env.reset()
        command = env.command_manager.get_command("control").clone()
        self.assertEqual(obs["actor"].shape, (2, 13))
        self.assertFalse(torch.equal(command[0], command[1]))
        self.assertTrue(
            bool(
                (
                    (command[:, 0] >= math.radians(-2))
                    & (command[:, 0] <= math.radians(5))
                ).all()
            )
        )
        self.assertTrue(bool(((command[:, 1] >= 240) & (command[:, 1] <= 300)).all()))
        self.assertTrue(bool(((command[:, 2] >= 47) & (command[:, 2] <= 53)).all()))
        angles = to_euler(env.read_state().quaternion)
        torch.testing.assert_close(obs["actor"][:, 9], angles[:, 1] - command[:, 0])
        expected_heading = (
            torch.rad2deg(angles[:, 2]) - command[:, 1] + 180
        ).remainder(360) - 180
        torch.testing.assert_close(
            obs["actor"][:, 10], expected_heading, atol=1e-4, rtol=0
        )
        torch.testing.assert_close(
            obs["actor"][:, 12], obs["actor"][:, 11] - command[:, 2]
        )
        policy = load_baseline_policy_cfg(TASK).build(env)
        env.step(policy(obs))
        obs, _ = env.reset(env_ids=torch.tensor([1]))
        torch.testing.assert_close(
            env.command_manager.get_command("control")[0], command[0]
        )
        _, _, terminated, _, extras = env.step(policy(obs))
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertFalse(bool(extras["fault_codes"].any()))
        report = env.recorder_manager.get_term("evaluation").summary()
        self.assertEqual(report["tracking"]["samples"], 4)
        self.assertEqual(report["termination_counts"]["episode_limit"], 1)
        self.assertEqual(
            set(report["tracking"]["channels"]),
            {"pitch_rad", "heading_deg", "airspeed_m_s"},
        )

    def test_baseline_play_and_matched_tracking_comparison(self):
        options = PlayConfig(
            agent="baseline", num_envs=2, device="cpu", steps=3, physics_mode="eager"
        )
        for task in (
            "Jsblab-Heading-C172P",
            "Jsblab-Cruise-C172P",
            "Jsblab-Cruise-Joint-C172P",
            TASK,
        ):
            with self.subTest(task=task):
                baseline = run_play(task, options)
                self.assertEqual(baseline["agent"], "baseline")
                self.assertEqual(baseline["faulted_transitions"], 0)
                self.assertIn("baseline_policy", baseline)
                self.assertEqual(baseline["task_metrics"]["tracking"]["samples"], 6)
        zero = run_play(TASK, replace(options, agent="zero"))
        comparison = compare_tracking(zero, baseline)
        self.assertTrue(comparison["passed"])
        with self.assertRaisesRegex(ValueError, "seed"):
            compare_tracking({**zero, "seed": 999}, baseline)
