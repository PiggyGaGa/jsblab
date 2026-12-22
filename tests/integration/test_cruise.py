"""TST-424/425. User-run checks for tracking metrics and batched cruise control."""

import json
import math
import unittest
from types import SimpleNamespace

import torch
from jsblab.analysis.tracking import TrackingStatistics
from jsblab.envs import ManagerBasedRlEnv
from jsblab.envs.mdp.events import reset_flight_state_uniform
from jsblab.scripts.train import TrainConfig
from jsblab.tasks.basic_control.mdp.rewards import recovery_rate
from jsblab.tasks.registry import load_env_cfg
from jsbsim_torch import FlightState
from jsbsim_torch.math.rotation import from_euler, rotate

TASK = "Jsblab-Cruise-C172P"


class TrackingTests(unittest.TestCase):
    def test_settling_overshoot_drift_and_action_rms(self):
        monitor = TrackingStatistics(
            num_envs=1,
            num_actions=1,
            device="cpu",
            dt=1.0,
            tolerances={"x": 1.0},
            window_s=2,
            stability_s=3,
        )
        monitor.reset(torch.tensor([0]), torch.tensor([[4.0]]))
        for error, action in zip([2, -1, 0, 0], [0, 1, 1, 0], strict=True):
            monitor.update(torch.tensor([[error]]), torch.tensor([[action]]))
        report = monitor.summary()
        self.assertEqual(report, monitor.summary())
        channel = report["channels"]["x"]
        self.assertAlmostEqual(channel["rmse"], math.sqrt(5 / 4))
        self.assertEqual(channel["peak_absolute_error"], 2)
        self.assertEqual(channel["mean_overshoot"], 1)
        self.assertEqual(channel["mean_settling_time_s"], 2)
        self.assertEqual(channel["mean_absolute_drift_per_s"], 1)
        self.assertEqual(channel["tail_bias"], 0)
        self.assertEqual(channel["tail_drift_per_s"], 0)
        self.assertEqual(report["joint_fraction_in_band"], 0.75)
        self.assertEqual(report["fraction_of_rows_with_sustained_hold"], 1)
        self.assertAlmostEqual(report["action_delta_rms"][0], math.sqrt(2 / 3))

    def test_wrap_and_partial_reset_do_not_create_jumps(self):
        monitor = TrackingStatistics(
            num_envs=2,
            num_actions=1,
            device="cpu",
            dt=1.0,
            tolerances={"course": 5},
            periods={"course": 360},
            window_s=2,
        )
        monitor.reset(torch.arange(2), torch.tensor([[178], [0]]))
        monitor.update(torch.tensor([[179], [0]]), torch.tensor([[0], [1]]))
        monitor.reset(torch.tensor([1]), torch.tensor([[-90]]))
        monitor.update(torch.tensor([[-179], [-90]]), torch.tensor([[0], [-1]]))
        report = monitor.summary()
        self.assertEqual(report["segments"], 3)
        self.assertEqual(report["tail_segments"], 1)
        self.assertEqual(report["action_delta_rms"], [0])
        self.assertIsNone(report["fraction_of_rows_with_sustained_hold"])
        channel = report["channels"]["course"]
        self.assertEqual(abs(channel["tail_bias"]), 180)
        self.assertEqual(channel["tail_drift_per_s"], 2)
        self.assertEqual(channel["mean_overshoot"], 0)
        self.assertAlmostEqual(channel["mean_absolute_drift_per_s"], 0.5)
        self.assertIsNone(channel["mean_settling_time_s"])
        json.dumps(report, allow_nan=False)

    def test_recovery_direction_and_limits(self):
        signals = torch.tensor([[100, -2], [100, 2], [-1000, 3], [0, 0], [0, 2.0]])
        command = SimpleNamespace(flight_sample=lambda: signals)
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: command)
        )
        score = recovery_rate(env, 0, 1, gain=0.02, limit=3, std=1.5)
        torch.testing.assert_close(score[[0, 2, 3]], torch.ones(3))
        self.assertLess(score[1], score[0])
        self.assertLess(score[4], score[3])

    def test_climb_perturbation_uses_navigation_frame(self):
        state = FlightState.zeros(2, dtype=torch.float64)
        state.quaternion.copy_(
            from_euler(state.data.new_tensor([[0.3, 0.1, 1.0], [0, 0, 0]]))
        )
        env = SimpleNamespace(
            reset_state=state,
            reset_uniform=lambda width, stream: state.data.new_zeros((2, width)),
        )
        reset_flight_state_uniform(
            env, torch.arange(2), {}, climb_offset_range_m_s=(1, 1)
        )
        expected = state.data.new_tensor([[0.0, 0.0, -1.0]]).expand(2, -1)
        torch.testing.assert_close(
            rotate(state.quaternion, state.velocity_body), expected
        )


class CruiseTests(unittest.TestCase):
    def test_registered_modes_and_legacy_compatibility(self):
        config = TrainConfig.from_task(TASK)
        self.assertEqual(config.post_train_eval_steps, 1500)
        self.assertEqual(config.env.episode_length_s, 180.0)
        self.assertIsNone(load_env_cfg(TASK, play=True).episode_length_s)
        self.assertIn("flight_start", config.env.events)
        self.assertEqual(list(config.env.actions), ["surfaces", "power"])
        self.assertIn("action_rate", config.env.rewards)
        self.assertIn("Airspeed", config.env.viewer.signal_comparisons)
        old = TrainConfig.from_task("Jsblab-Heading-C172P")
        self.assertEqual(old.post_train_eval_steps, 0)
        self.assertEqual(list(old.env.actions), ["surfaces"])
        self.assertEqual(list(old.env.rewards), ["standard"])
        self.assertFalse(old.env.events)

    def test_batched_trim_throttle_course_rate_and_terminal_sample(self):
        cfg = load_env_cfg(TASK, play=True)
        cfg.scene.num_envs = 2
        cfg.seed = 67
        cfg.episode_length_s = 0.6
        env = ManagerBasedRlEnv(cfg, "cpu")
        self.addCleanup(env.close)
        initial, _ = env.reset()
        self.assertEqual(initial["actor"].shape, (2, 15))
        self.assertEqual(env.num_actions, 4)
        self.assertIsNotNone(env.runtime.trim_result)
        self.assertFalse(initial["actor"][:, 14].any())
        self.assertFalse(torch.equal(initial["actor"][0], initial["actor"][1]))
        target = env.command_manager.get_command("track")
        torch.testing.assert_close(
            target, torch.tensor([[5000.0, 270.0, 50.0]]).expand(2, -1)
        )
        observed, reward, _, _, extras = env.step(torch.zeros(2, 4))
        self.assertTrue(torch.isfinite(reward).all())
        torch.testing.assert_close(
            extras["processed_actions"], env.runtime.trim_result.controls
        )
        torch.testing.assert_close(
            observed["actor"][:, 11], env.runtime.sample_environment().air.speed
        )
        torch.testing.assert_close(
            observed["actor"][:, 12], observed["actor"][:, 11] - 50
        )
        change = observed["actor"][:, 10] - initial["actor"][:, 10]
        torch.testing.assert_close(
            observed["actor"][:, 14], change / env.step_dt, atol=5e-4, rtol=1e-4
        )
        env.reset(env_ids=torch.tensor([1]))
        actions = torch.zeros(2, 4)
        actions[:, 3] = torch.tensor([-1.0, 1.0])
        _, _, _, _, extras = env.step(actions)
        power = env.runtime.controls.view(extras["processed_actions"], "throttle")
        torch.testing.assert_close(power.flatten(), torch.tensor([0.0, 1.0]))
        final, _, done, _, extras = env.step(torch.zeros(2, 4))
        self.assertEqual(done.tolist(), [True, False])
        self.assertEqual(final["actor"][0, 14].item(), 0)
        report = env.recorder_manager.get_term("evaluation").summary()
        self.assertEqual(report["tracking"]["samples"], 6)
        self.assertEqual(report["tracking"]["segments"], 3)
        self.assertIn("airspeed_m_s", report["tracking"]["channels"])
        self.assertEqual(len(report["tracking"]["action_delta_rms"]), 4)
        json.dumps(report, allow_nan=False)
