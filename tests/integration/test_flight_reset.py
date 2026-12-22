"""ENV-018–020, TST-406/419/423. User-run CPU checks for flight resets."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from jsblab.envs import ManagerBasedRlEnv
from jsblab.envs.mdp.events import reset_flight_state_uniform
from jsblab.tasks.basic_control.basic_control_env_cfg import track_terminations
from jsblab.tasks.basic_control.config.c172p.env_cfgs import (
    c172p_cfg,
    randomized_start_cfg,
)
from jsblab.tasks.registry import load_env_cfg, load_rl_cfg
from jsbsim_torch import FlightState
from jsbsim_torch.math.rotation import to_euler


class FlightResetTests(unittest.TestCase):
    def test_registered_termination_settings_by_task_and_mode(self):
        for task in (
            "Jsblab-Heading-C172P",
            "Jsblab-Turn-C172P",
            "Jsblab-Heading-Trim-C172P",
            "Jsblab-Heading-Random-C172P",
        ):
            with self.subTest(task=task):
                train = load_env_cfg(task)
                play = load_env_cfg(task, play=True)
                self.assertAlmostEqual(train.episode_length_s, 59.8)
                self.assertTrue(train.is_finite_horizon)
                self.assertIsNone(play.episode_length_s)
                self.assertNotIn("evaluation", train.recorders)
                self.assertIn("evaluation", play.recorders)
                for cfg in (train, play):
                    self.assertTrue(cfg.auto_reset)
                    self.assertEqual(set(cfg.terminations), {"altitude_limit"})
                    limit = cfg.terminations["altitude_limit"]
                    self.assertFalse(limit.time_out)
                    self.assertEqual(limit.params["threshold_ft"], 1000.0)
                play.terminations.clear()
                self.assertIn("altitude_limit", train.terminations)
                self.assertIn(
                    "altitude_limit", load_env_cfg(task, play=True).terminations
                )

    def test_factory_overrides_are_local_to_one_mode(self):
        for factory in (c172p_cfg, randomized_start_cfg):
            with self.subTest(factory=factory.__name__):
                train = factory(
                    episode_length_s=45.0,
                    terminations=track_terminations(altitude_limit_ft=700.0),
                )
                play = factory(play=True, terminations={})
                timed = factory(play=True, episode_length_s=20.0)
                self.assertEqual(train.episode_length_s, 45.0)
                self.assertEqual(
                    train.terminations["altitude_limit"].params["threshold_ft"], 700.0
                )
                self.assertIsNone(play.episode_length_s)
                self.assertEqual(play.terminations, {})
                self.assertEqual(timed.episode_length_s, 20.0)
                self.assertEqual(
                    timed.terminations["altitude_limit"].params["threshold_ft"], 1000.0
                )

    def test_play_horizon_is_independent_and_still_resets_on_deviation(self):
        task = "Jsblab-Heading-C172P"
        self.assertAlmostEqual(load_env_cfg(task).episode_length_s, 59.8)
        cfg = load_env_cfg(task, play=True)
        self.assertIsNone(cfg.episode_length_s)
        cfg.scene.num_envs = 2
        env = ManagerBasedRlEnv(cfg, "cpu")
        self.addCleanup(env.close)
        state = env.sim.read_initial_state()
        state.position_ned[1, 2] -= 400.0
        env.reset(options={"state": state})
        env.episode_length_buf[:] = 298
        _, _, done, truncated, extras = env.step(torch.zeros(2, 3))
        self.assertEqual(done.tolist(), [False, True])
        self.assertFalse(truncated.any())
        self.assertFalse(extras["termination_terms"]["episode_limit"].any())
        self.assertEqual(
            extras["termination_terms"]["altitude_limit"].tolist(), [False, True]
        )
        self.assertEqual(env.episode_length_buf.tolist(), [299, 0])
        self.assertTrue(torch.isfinite(extras["log"]["Episode_Reward/standard"]))

        limited = c172p_cfg(play=True, episode_length_s=0.4, terminations={})
        limited.scene.num_envs = 1
        other = ManagerBasedRlEnv(limited, "cpu")
        self.addCleanup(other.close)
        off_target = other.sim.read_initial_state()
        off_target.position_ned[0, 2] -= 400.0
        other.reset(options={"state": off_target})
        _, _, done, _, extras = other.step(torch.zeros(1, 3))
        self.assertFalse(done.item())
        self.assertNotIn("altitude_limit", extras["termination_terms"])
        _, _, done, _, extras = other.step(torch.zeros(1, 3))
        self.assertTrue(extras["termination_terms"]["episode_limit"].item())
        self.assertTrue(done.item())
        self.assertEqual(other.episode_length_buf.item(), 0)

    def test_ned_offsets_and_invalid_ranges(self):
        state = FlightState.zeros(2, dtype=torch.float64)
        env = SimpleNamespace(
            reset_state=state,
            reset_uniform=MagicMock(return_value=torch.zeros_like(state.data[:, :7])),
        )
        ids = torch.tensor([5, 2])
        reset_flight_state_uniform(env, ids, {"x": (4, 4), "y": (-2, -2), "z": (3, 3)})
        self.assertEqual(state.position_ned.tolist(), [[4, -2, 3]] * 2)
        for pose, speed in (
            ({"altitude": (0, 1)}, (1, 1)),
            ({"x": (1, 0)}, (1, 1)),
            ({"yaw": (0, math.nan)}, (1, 1)),
            ({}, (0, 1)),
        ):
            with self.assertRaises(ValueError):
                reset_flight_state_uniform(env, ids, pose, speed)
        env.reset_uniform.assert_called_once_with(7, stream=13)

    def test_random_start_reproducible_bounds_commands_and_partial_reset(self):
        task = "Jsblab-Heading-Random-C172P"
        self.assertEqual(load_rl_cfg(task).experiment_name, "c172p_track_random")
        self.assertFalse(load_env_cfg("Jsblab-Heading-Trim-C172P").events)

        def make_env(play):
            cfg = load_env_cfg(task, play=play)
            cfg.scene.num_envs = 4
            cfg.seed = 192
            env = ManagerBasedRlEnv(cfg, "cpu")
            self.addCleanup(env.close)
            env.reset()
            return env

        left, right = make_env(False), make_env(True)
        initial = left.read_state()
        torch.testing.assert_close(initial.data, right.read_state().data)
        trim = left.sim.read_initial_state()
        delta = initial.position_ned - trim.position_ned
        self.assertTrue((delta[:, :2] == 0).all())
        self.assertTrue((delta[:, 2].abs() <= 30).all())
        angles = torch.rad2deg(to_euler(initial.quaternion) - to_euler(trim.quaternion))
        self.assertTrue((angles.abs() <= angles.new_tensor([10, 3, 15])).all())
        speed = initial.velocity_body.norm(dim=1)
        self.assertTrue(((speed >= 48) & (speed <= 52)).all())
        for field in (delta[:, 2], *angles.unbind(1), speed):
            self.assertGreater(field.unique().numel(), 1)
        torch.testing.assert_close(
            torch.nn.functional.normalize(initial.velocity_body),
            torch.nn.functional.normalize(trim.velocity_body),
        )
        torch.testing.assert_close(initial.systems, trim.systems)
        torch.testing.assert_close(
            left.scene.controls, left.runtime.trim_result.controls
        )
        targets = left.command_manager.get_command("track")
        self.assertEqual(targets.tolist(), [[5000, 270]] * 4)
        left.reset(env_ids=torch.tensor([3, 1]))
        right.reset(env_ids=torch.tensor([1, 3]))
        current = left.read_state()
        torch.testing.assert_close(current.data, right.read_state().data)
        torch.testing.assert_close(current.data[[0, 2]], initial.data[[0, 2]])
        self.assertFalse(torch.equal(current.data[3], initial.data[3]))
        left.reset(
            env_ids=torch.tensor([1]),
            options={"state": left.sim.read_initial_state([1])},
        )
        torch.testing.assert_close(left.read_state().data[1], trim.data[1])
        left.episode_length_buf[2] = left.max_episode_length - 1
        _, _, done, _, extras = left.step(torch.zeros(4, 3))
        self.assertEqual(extras["fault_codes"].tolist(), [0] * 4)
        self.assertEqual(done.tolist(), [False, False, True, False])
        self.assertEqual(left.runtime.episodes.tolist(), [0, 2, 1, 1])
        right.reset(env_ids=torch.tensor([2]))
        torch.testing.assert_close(
            left.read_state().data[2], right.read_state().data[2]
        )
