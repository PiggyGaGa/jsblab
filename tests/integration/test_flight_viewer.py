"""VIS-001–004, TST-372–374: user-run flight viewer checks; no PPO training."""

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jsblab
import numpy as np
import torch
import tyro
from jsblab.scripts.play import PlayConfig, run_play
from jsblab.viewer.base import BaseViewer, ViewerAction
from jsblab.viewer.flight import FlightViserViewer
from jsblab.viewer.flight_scene import FlightTrail, FlightViserScene, ned_to_enu
from jsblab.viewer.viewer_config import ViewerConfig
from jsblab.viewer.viser_controls import create_playback_controls
from jsbsim_torch import PhysicsProfiler
from jsbsim_torch.math.rotation import from_euler, to_matrix

TASK = "Jsblab-Heading-C172P"


class FlightGeometryTests(unittest.TestCase):
    def test_ned_to_enu_position_and_nontrivial_body_attitude(self):
        # Scalar, singleton, batch and nested batch all preserve active rotations.
        for dtype in (torch.float32, torch.float64):
            for batch in ((), (1,), (3,), (2, 3)):
                with self.subTest(dtype=dtype, batch=batch):
                    position = torch.tensor([1.0, 2.0, 3.0], dtype=dtype).expand(
                        *batch, 3
                    )
                    angles = (
                        torch.arange(math.prod(batch) * 3, dtype=dtype).reshape(
                            *batch, 3
                        )
                        * 0.1
                        + 0.1
                    )
                    quaternion = from_euler(angles)
                    actual_position, actual_quaternion = ned_to_enu(
                        position, quaternion
                    )
                    basis = torch.tensor(
                        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
                        dtype=dtype,
                    )
                    torch.testing.assert_close(
                        actual_position,
                        torch.tensor([2.0, 1.0, -3.0], dtype=dtype).expand(*batch, 3),
                    )
                    torch.testing.assert_close(
                        to_matrix(actual_quaternion), basis @ to_matrix(quaternion)
                    )
                    torch.testing.assert_close(
                        torch.linalg.det(to_matrix(actual_quaternion)),
                        torch.ones(batch, dtype=dtype),
                    )
                    self.assertEqual(actual_quaternion.dtype, dtype)
                    self.assertEqual(actual_quaternion.device, quaternion.device)
                    _, negated = ned_to_enu(position, -quaternion)
                    torch.testing.assert_close(
                        to_matrix(negated), to_matrix(actual_quaternion)
                    )

    def test_level_north_east_and_nose_up_directions(self):
        # FRD +x nose: north -> ENU +y, east -> +x, positive pitch -> up.
        for yaw, expected in ((0.0, [0.0, 1.0, 0.0]), (math.pi / 2, [1.0, 0.0, 0.0])):
            q = from_euler(torch.tensor([0.0, 0.0, yaw], dtype=torch.float64))
            _, display = ned_to_enu(torch.zeros(3, dtype=torch.float64), q)
            torch.testing.assert_close(
                to_matrix(display)[:, 0],
                torch.tensor(expected, dtype=torch.float64),
                atol=1e-12,
                rtol=1e-12,
            )
        q = from_euler(torch.tensor([0.0, math.pi / 6, 0.0], dtype=torch.float64))
        _, display = ned_to_enu(torch.zeros(3, dtype=torch.float64), q)
        self.assertAlmostEqual(to_matrix(display)[2, 0].item(), 0.5)

    def test_trail_is_owned_bounded_deduplicated_and_breaks_at_resets(self):
        trail = FlightTrail(3)
        point = np.zeros(3)
        trail.append(point, key=(0, 0), step=0)
        point[:] = 99
        np.testing.assert_array_equal(trail.points[0], np.zeros(3))
        trail.append(point, key=(0, 0), step=0)
        self.assertEqual(len(trail.points), 1)
        for step in range(1, 5):
            trail.append(np.ones(3) * step, key=(0, 0), step=step)
        self.assertEqual(trail.segments().shape, (2, 2, 3))
        self.assertEqual(trail.points[0][0], 2)
        trail.append(point, key=(0, 1), step=5)
        self.assertEqual(trail.segments().shape, (0, 2, 3))
        trail.append(point, key=(1, 0), step=5)
        self.assertEqual(len(trail.points), 1)
        trail.clear()
        self.assertEqual(trail.segments().shape, (0, 2, 3))
        with self.assertRaises(ValueError):
            FlightTrail(1)

    def test_parallel_glyph_slots_and_single_row_limit(self):
        from jsbsim_torch import FlightState

        server = MagicMock()
        server.scene.add_frame.side_effect = lambda *args, **kwargs: MagicMock()
        cfg = ViewerConfig(attitude_spacing=30.0)
        scene = FlightViserScene(server, cfg, num_envs=8)
        state = FlightState.zeros(8)
        env = SimpleNamespace(
            sim=SimpleNamespace(
                read_state=MagicMock(
                    side_effect=lambda ids: FlightState(state.data[ids])
                )
            ),
            runtime=SimpleNamespace(episodes=torch.zeros(8, dtype=torch.int64)),
            common_step_counter=0,
        )
        scene.sample(env, 7)
        env.sim.read_state.assert_called_once_with([0, 7, 2])
        np.testing.assert_array_equal(scene.attitude_center, [30, 0, 0])
        np.testing.assert_array_equal(scene.display_position, [30, 0, 0])
        np.testing.assert_array_equal(scene._glyphs[2].position, [60, 0, 0])
        scene.sample(env, 2)
        self.assertEqual(scene._ids, [0, 7, 2])
        np.testing.assert_array_equal(scene._glyphs[1].position, [30, 0, 0])
        scene.sample(env, 7)
        scene.set_mode("Trajectory")
        np.testing.assert_array_equal(scene._glyphs[2].position, scene.position)
        env.runtime.episodes[2] += 1
        state.position_ned[2, 2] = -50
        scene.sample(env, 7)
        np.testing.assert_array_equal(scene._glyphs[2].position, [0, 0, 50])
        self.assertEqual(len(scene.trail.points), 1)
        scene.set_show_only_selected(True)
        scene.sample(env, 7)
        self.assertFalse(scene._glyphs[2].visible)
        env.sim.read_state.assert_called_with([7])
        scene.set_show_only_selected(False)
        scene.sample(env, 7)
        self.assertEqual(scene._ids, [0, 7, 2])
        scene.sample(env, 4)
        self.assertEqual(scene._ids, [0, 4, 2])
        cfg.max_extra_envs = 0
        self.assertEqual(FlightViserScene(server, cfg, num_envs=8).capacity, 1)
        cfg.max_extra_envs = -1
        with self.assertRaises(ValueError):
            FlightViserScene(server, cfg, num_envs=8)

    def test_scene_selects_before_readback_and_never_mutates_state(self):
        from jsbsim_torch import FlightState

        state = FlightState.zeros(1)
        state.data[0, :3] = torch.tensor([1.0, 2.0, 3.0])
        server = MagicMock()
        scene = FlightViserScene(server, ViewerConfig(flight_scene_mode="Trajectory"))
        env = SimpleNamespace(
            sim=SimpleNamespace(read_state=MagicMock(return_value=state)),
            runtime=SimpleNamespace(episodes=torch.tensor([0, 4, 0])),
            common_step_counter=7,
        )
        before = state.data.clone()
        scene.sample(env, 1)
        scene.sample(env, 1)
        env.sim.read_state.assert_called_once_with([1])
        torch.testing.assert_close(state.data, before)
        np.testing.assert_array_equal(scene.position, [2.0, 1.0, -3.0])
        env.common_step_counter += 1
        state.data[0, 0] += 1
        scene.sample(env, 1)
        scene.update_trail()
        self.assertEqual(server.scene.add_line_segments.call_count, 1)
        scene.update_trail()
        self.assertEqual(server.scene.add_line_segments.call_count, 1)
        env.runtime.episodes[1] += 1
        scene.sample(env, 1)
        scene.update_trail()
        self.assertEqual(len(scene.trail.points), 1)
        server.scene.add_line_segments.return_value.remove.assert_called_once()
        state.data[0, 6:10].zero_()
        env.common_step_counter += 1
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            scene.sample(env, 1)


def fake_environment():
    env = MagicMock()
    env.cfg.viewer = ViewerConfig(distance=80.0)
    env.num_envs = 2
    env.unwrapped = env
    env.step_dt = 0.2
    env.extras = {
        "fault_codes": torch.zeros(2, dtype=torch.int64),
        "termination_terms": {"observation_fault": torch.zeros(2, dtype=torch.bool)},
    }
    env.step.return_value = (None, None, torch.zeros(2, dtype=torch.bool), env.extras)
    return env


class PlaybackTests(unittest.TestCase):
    def viewer(self):
        env = fake_environment()
        viewer = FlightViserViewer(env, lambda _obs: torch.zeros(2, 3))
        viewer._scene = MagicMock()
        return viewer, env

    def test_uses_upstream_scheduler_pause_single_step_and_speed_queue(self):
        viewer, env = self.viewer()
        self.assertIs(FlightViserViewer.tick, BaseViewer.tick)
        self.assertIs(FlightViserViewer._step_physics, BaseViewer._step_physics)
        viewer.request_single_step()
        viewer._process_actions()
        self.assertEqual(env.step.call_count, 1)
        viewer.request_speed_up()
        viewer._process_actions()
        self.assertEqual(viewer.get_status().speed_multiplier, 2.0)
        viewer.request_reset_speed()
        viewer._process_actions()
        viewer.resume()
        with patch("jsblab.viewer.base.time.perf_counter", return_value=100.0):
            viewer._step_physics(0.4)
        self.assertEqual(env.step.call_count, 3)
        viewer.request_single_step()
        viewer._process_actions()
        self.assertEqual(env.step.call_count, 3)  # Single-step is paused-only.
        viewer.request_reset()
        viewer._process_actions()
        env.reset.assert_called_once()
        self.assertEqual(viewer.get_status().step_count, 0)
        viewer._scene.clear.assert_called_once()
        self.assertEqual(viewer.session_summary()["steps"], 3)

    def test_resume_excludes_paused_time_and_frames_from_actual_rt(self):
        viewer, _ = self.viewer()
        viewer._stats_frames = 120
        viewer._stats_steps = 5
        with patch("jsblab.viewer.base.time.perf_counter", return_value=90.0):
            viewer.resume()
        self.assertEqual(viewer._stats_frames, 0)
        self.assertEqual(viewer._stats_steps, 0)
        viewer._stats_steps = 5
        with patch("jsblab.viewer.base.time.perf_counter", return_value=91.0):
            viewer._update_stats()
        self.assertAlmostEqual(viewer.actual_realtime, 1.0)

    def test_callbacks_enqueue_actions_without_stepping_in_server_threads(self):
        server = MagicMock()
        handles = {}
        callbacks = {}

        def add(label, **_kwargs):
            handle = MagicMock()
            handle.on_click.side_effect = lambda fn: callbacks.setdefault(label, fn)
            handles[label] = handle
            return handle

        server.gui.add_button.side_effect = add
        server.gui.add_button_group.side_effect = add
        fake_viser = SimpleNamespace(
            Icon=SimpleNamespace(
                PLAYER_PLAY="play", PLAYER_PAUSE="pause", PLAYER_TRACK_NEXT="step"
            )
        )
        viewer, env = self.viewer()
        with patch.dict("sys.modules", {"viser": fake_viser}):
            create_playback_controls(server, viewer)
        callbacks["Step"](None)
        env.step.assert_not_called()
        viewer._process_actions()
        self.assertEqual(env.step.call_count, 1)
        callbacks["Speed"](SimpleNamespace(target=SimpleNamespace(value="Faster")))
        viewer._process_actions()
        self.assertEqual(viewer.get_status().speed_multiplier, 2.0)
        callbacks["Play"](None)
        viewer._process_actions()
        self.assertFalse(viewer.get_status().paused)

    def test_fault_pauses_and_reset_clears_error(self):
        viewer, env = self.viewer()
        env.extras["fault_codes"][1] = 1  # Includes unselected environments.
        self.assertFalse(viewer._execute_step())
        self.assertTrue(viewer.get_status().paused)
        self.assertIn("faults", viewer.get_status().last_error)
        viewer.reset_environment()
        self.assertIsNone(viewer.get_status().last_error)

    def test_environment_switch_and_camera_follow_preserve_user_orbit(self):
        viewer, env = self.viewer()
        camera = SimpleNamespace(position=np.zeros(3), look_at=np.zeros(3))
        viewer._server = MagicMock()
        viewer._server.get_clients.return_value = {1: SimpleNamespace(camera=camera)}
        viewer._scene.attitude_center = np.array([8.0, 0.0, 0.0])
        viewer._sync_cameras()
        camera.position += [4.0, 2.0, 1.0]
        camera.look_at += [1.0, 2.0, 3.0]
        old, target = camera.position.copy(), camera.look_at.copy()
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("env", 1))
        viewer._sync_cameras()
        np.testing.assert_array_equal(camera.position, old)
        np.testing.assert_array_equal(camera.look_at, target)
        self.assertEqual(viewer._env_idx, 1)
        env.step.assert_not_called()
        viewer._scene.position = np.array([10.0, 20.0, 30.0])
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("mode", "Trajectory"))
        viewer._sync_cameras()
        camera.position += np.array([4.0, 2.0, 1.0])  # User orbit/pan offset.
        old = camera.position.copy()
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("env", 0))
        viewer._scene.position += [100.0, 200.0, 300.0]
        viewer._sync_cameras()
        np.testing.assert_array_equal(camera.position, old)
        viewer._scene.position += np.array([5.0, 0.0, 0.0])
        viewer._sync_cameras()
        np.testing.assert_allclose(camera.position - old, [5.0, 0.0, 0.0])
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("follow", False))
        old = camera.position.copy()
        viewer._scene.position += 5
        viewer._sync_cameras()
        np.testing.assert_allclose(camera.position, old)

    def test_external_server_is_not_stopped_and_owned_close_is_idempotent(self):
        env = fake_environment()
        external = MagicMock()
        viewer = FlightViserViewer(env, lambda _obs: None, viser_server=external)
        viewer.close()
        external.stop.assert_not_called()
        viewer, _ = self.viewer()
        viewer._server = MagicMock()
        viewer.close()
        viewer.close()
        viewer._server.stop.assert_called_once()


class FlightPlayTests(unittest.TestCase):
    def test_cli_viewer_selection_keeps_headless_default(self):
        self.assertEqual(PlayConfig().viewer, "none")
        self.assertEqual(PlayConfig().physics_profile_steps, 0)
        self.assertEqual(PlayConfig().physics_mode, "auto")
        self.assertIsNone(PlayConfig().steps)
        self.assertIsNone(PlayConfig().episode_length_s)
        cfg = tyro.cli(
            PlayConfig,
            args=[
                "--viewer",
                "viser",
                "--agent",
                "zero",
                "--steps",
                "2",
                "--max-extra-envs",
                "3",
                "--episode-length-s",
                "600",
                "--physics-profile-steps",
                "1",
                "--physics-warmup-steps",
                "1",
                "--physics-mode",
                "compiled",
            ],
            config=jsblab.TYRO_FLAGS,
        )
        self.assertEqual(cfg.viewer, "viser")
        self.assertEqual(cfg.max_extra_envs, 3)
        self.assertEqual(cfg.steps, 2)
        self.assertEqual(cfg.episode_length_s, 600)
        self.assertEqual(cfg.physics_profile_steps, 1)
        self.assertEqual(cfg.physics_warmup_steps, 1)
        self.assertEqual(cfg.physics_mode, "compiled")

    def test_headless_physics_breakdown(self):
        """VIS-029, TST-429. Profile the same backend with no Viser client."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "profile.json"
            result = run_play(
                TASK,
                PlayConfig(
                    agent="zero",
                    num_envs=1,
                    steps=2,
                    device="cpu",
                    physics_mode="eager",
                    physics_profile_steps=1,
                    physics_warmup_steps=1,
                    output=str(output),
                ),
            )
            profile = json.loads(output.read_text())["physics_breakdown"]
            self.assertEqual(profile, result["physics_breakdown"])
            self.assertEqual(profile["warmed_steps"], 1)
            self.assertEqual(profile["measured_steps"], 1)
            self.assertTrue(profile["complete"])
            phases = {phase["name"] for phase in profile["phases"]}
            self.assertTrue(
                {"Aerodynamics", "Engine demand", "Propeller", "Table lookup"} <= phases
            )

    def test_play_routes_to_viewer_and_writes_distinct_session_report(self):
        viewer = MagicMock()
        viewer.session_summary.return_value = {
            "format": "jsblab-viewer/v1",
            "viewer": "viser",
            "steps": 2,
            "last_error": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "session.json"
            with patch(
                "jsblab.viewer.FlightViserViewer", return_value=viewer
            ) as factory:
                result = run_play(
                    TASK,
                    PlayConfig(
                        agent="zero",
                        num_envs=2,
                        steps=2,
                        device="cpu",
                        physics_mode="eager",
                        viewer="viser",
                        output=str(output),
                    ),
                )
            factory.assert_called_once()
            viewer.run.assert_called_once_with(num_steps=2)
            self.assertIsNone(result["episode_length_s"])
            viewer.close.assert_called_once()
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertNotIn("mean_reward", result)
            self.assertNotIn("task_metrics", result)

    def test_continuous_viser_session_can_have_finite_episodes(self):
        with patch("jsblab.viewer.FlightViserViewer") as factory:
            viewer = factory.return_value
            viewer.session_summary.return_value = {"last_error": None}
            report = run_play(
                TASK,
                PlayConfig(
                    agent="zero",
                    viewer="viser",
                    device="cpu",
                    physics_mode="eager",
                    num_envs=1,
                    episode_length_s=600,
                ),
            )
            viewer.run.assert_called_once_with(num_steps=None)
            self.assertEqual(report["episode_length_s"], 600)
            self.assertEqual(factory.call_args.args[0].max_episode_length, 3000)

    @unittest.skipUnless(
        importlib.util.find_spec("viser"),
        "Install jsblab[viewer] for the real service test",
    )
    def test_real_viser_scene_and_native_single_steps_without_browser(self):
        import viser
        from jsblab.envs import ManagerBasedRlEnv
        from jsblab.rl import RslRlVecEnvWrapper
        from jsblab.tasks.registry import load_env_cfg

        cfg = load_env_cfg(TASK, play=True)
        cfg.scene.num_envs = 2
        wrapped = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, "cpu"))
        server = viser.ViserServer(host="127.0.0.1", port=0, label="jsblab-test")
        viewer = FlightViserViewer(
            wrapped,
            lambda _obs: torch.zeros((2, wrapped.num_actions)),
            viser_server=server,
        )
        try:
            with (
                patch.object(
                    viser.GuiTabGroupHandle,
                    "add_tab",
                    autospec=True,
                    side_effect=viser.GuiTabGroupHandle.add_tab,
                ) as add_tab,
                patch.object(server.gui, "add_panel") as add_panel,
                patch.object(server.gui, "add_plotly") as add_plotly,
                patch("jsblab.viewer.flight_panel.FlightPanel.setup_tabs") as panel,
            ):
                viewer.setup()
                add_tab.assert_called_once()
                self.assertEqual(add_tab.call_args.args[1], "Playback")
                add_panel.assert_not_called()
                add_plotly.assert_not_called()
                panel.assert_not_called()
            history = viewer._analysis.history
            initial = history.snapshot()
            self.assertEqual(len(initial["rows"]), 1)
            self.assertIn(("Attitude", "Roll", "deg"), initial["columns"])
            target_altitude = ("Target altitude above NED origin", "ft")
            target_track = ("Target ground track (clockwise from north)", "deg")
            for signal in (target_altitude, target_track):
                self.assertIn(("Targets", *signal), initial["columns"])
            paired = [
                tuple(
                    initial["columns"][pair[key]][1:]
                    for key in ("target", "feedback", "error")
                )
                for pair in initial["comparisons"]
            ]
            self.assertEqual(
                paired,
                [
                    (
                        target_altitude,
                        ("Altitude above NED origin", "ft"),
                        ("Altitude error", "ft"),
                    ),
                    (
                        target_track,
                        ("Ground track", "deg"),
                        ("Ground track error", "deg"),
                    ),
                ],
            )
            mesh = viewer._scene._mesh
            self.assertIsInstance(mesh, viser.BatchedGlbHandle)
            self.assertEqual(mesh.batched_positions.shape, (2, 3))
            self.assertGreater(
                np.linalg.norm(np.diff(mesh.batched_positions, axis=0)), 10
            )
            viewer.request_action("CUSTOM", ("selected", True))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(mesh.batched_positions.shape, (1, 3))
            viewer.request_action("CUSTOM", ("selected", False))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(mesh.batched_positions.shape, (2, 3))
            # VIS-029, TST-429. GUI events are consumed on the stepping thread.
            self.assertNotIn("physics_breakdown", viewer.session_summary())
            sim = wrapped.unwrapped.sim
            viewer.request_action("CUSTOM", ("physics_profile", None))
            viewer._process_actions()
            self.assertTrue(sim.profiler.active)
            viewer.request_action("CUSTOM", ("physics_profile", None))
            viewer._process_actions()
            self.assertTrue(sim.profiler.stopped)
            sim.profiler = PhysicsProfiler(steps=1, warmup_steps=0)
            viewer.request_single_step()
            viewer._process_actions()
            viewer.request_single_step()
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(viewer.get_status().step_count, 2)
            delta = history.snapshot(initial["sequence"])
            self.assertFalse(delta["replace"])
            self.assertEqual(len(delta["rows"]), 2)
            self.assertIn(("Reward", "Total reward", ""), delta["columns"])
            self.assertLess(delta["rows"][0][1], delta["rows"][1][1])
            self.assertIsNone(viewer.get_status().last_error)
            self.assertEqual(viewer._display_mode, "Attitude")
            np.testing.assert_array_equal(viewer._scene._aircraft.position, np.zeros(3))
            self.assertFalse(viewer._scene._grid.visible)
            self.assertIn("Paused", viewer._status.content)
            self.assertIn("Steps: 2", viewer._status.content)
            self.assertIn("Physics", viewer._timing.content)
            profile = viewer.session_summary()["physics_breakdown"]
            self.assertIn("Complete", viewer._physics_panel.display.content)
            self.assertEqual(profile["measured_steps"], 1)
            calls = {row["name"]: row["calls_per_step"] for row in profile["phases"]}
            self.assertEqual(calls["Rigid body dynamics"], 4 * sim.config.decimation)
            self.assertEqual(calls["Flight controls"], 1)
            self.assertEqual(calls["Stage rotation"], 4 * sim.config.decimation)
            timing = viewer.session_summary()["host_ms_per_step"]
            for label in (
                "Policy + obs",
                "Physics",
                "Env overhead",
                "Checks + scene",
                "Analysis",
            ):
                self.assertGreaterEqual(timing[label], 0)
            snapshot = viewer.session_summary()["flight"]
            self.assertIn("Attitude", snapshot["groups"])
            self.assertIn("Environment", snapshot["groups"])
            self.assertNotIn("Task", snapshot["groups"])
            self.assertNotIn("Rewards", snapshot["groups"])
            json.dumps(snapshot, allow_nan=False)
            self.assertEqual(len(viewer._scene.trail.points), 3)
            viewer.request_action("CUSTOM", ("mode", "Trajectory"))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            np.testing.assert_array_equal(
                viewer._scene._aircraft.position, viewer._scene.position
            )
            viewer.request_action("CUSTOM", ("mode", "Attitude"))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            np.testing.assert_array_equal(viewer._scene._aircraft.position, np.zeros(3))
            viewer.request_reset()
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            reset = history.snapshot(delta["sequence"])
            self.assertFalse(reset["replace"])
            self.assertEqual(reset["resets"], [reset["sequence"]])
            self.assertEqual(len(history.snapshot()["rows"]), 4)
            self.assertEqual(reset["rows"][0][1], delta["rows"][-1][1])
            self.assertEqual(len(reset["rows"]), 1)
            reward = reset["columns"].index(("Reward", "Total reward", ""))
            self.assertIsNone(reset["rows"][0][2][reward])
            self.assertEqual(len(viewer._scene.trail.points), 1)
            for name in ("mujoco", "mujoco_warp", "warp", "mjviser"):
                self.assertNotIn(name, sys.modules)
            viewer.request_action("CUSTOM", ("env", 1))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(viewer._scene.trail.key[0], 1)
            switched = history.snapshot(reset["sequence"])
            self.assertTrue(switched["replace"])
            self.assertEqual(switched["resets"], [])
            self.assertEqual(switched["env"], 1)
            self.assertEqual(len(switched["rows"]), 1)
            self.assertEqual(viewer._scene._ids, [0, 1])
            self.assertEqual(viewer._scene._labels[1].text, "Env 1 (selected)")
            self.assertEqual(viewer.session_summary()["flight"]["key"][0], 1)
            self.assertEqual(len(viewer._scene.trail.points), 1)
            viewer.close()
            self.assertIsNone(sim.profiler)
            self.assertEqual(viewer.session_summary()["physics_breakdown"], profile)
        finally:
            viewer.close()
            server.stop()
            wrapped.close()


if __name__ == "__main__":
    unittest.main()
