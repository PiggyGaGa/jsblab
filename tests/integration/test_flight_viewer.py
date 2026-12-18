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
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("env", 1))
        self.assertEqual(viewer._env_idx, 1)
        env.step.assert_not_called()
        camera = SimpleNamespace(position=np.zeros(3), look_at=np.zeros(3))
        viewer._server = MagicMock()
        viewer._server.get_clients.return_value = {1: SimpleNamespace(camera=camera)}
        viewer._scene.position = np.array([10.0, 20.0, 30.0])
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("mode", "Trajectory"))
        viewer._sync_cameras()
        camera.position += np.array([4.0, 2.0, 1.0])  # User orbit/pan offset.
        old = camera.position.copy()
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
        cfg = tyro.cli(
            PlayConfig,
            args=["--viewer", "viser", "--agent", "zero", "--steps", "2"],
            config=jsblab.TYRO_FLAGS,
        )
        self.assertEqual(cfg.viewer, "viser")
        self.assertEqual(cfg.steps, 2)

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
                        viewer="viser",
                        output=str(output),
                    ),
                )
            factory.assert_called_once()
            viewer.run.assert_called_once_with(num_steps=2)
            viewer.close.assert_called_once()
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertNotIn("mean_reward", result)
            self.assertNotIn("task_metrics", result)

    @unittest.skipUnless(
        importlib.util.find_spec("viser") and importlib.util.find_spec("plotly"),
        "Install jsblab[viewer] (Viser and Plotly) for the real service test",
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
            viewer.setup()
            self.assertIsInstance(viewer._scene._mesh, viser.GlbHandle)
            viewer.request_single_step()
            viewer._process_actions()
            viewer.request_single_step()
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(viewer.get_status().step_count, 2)
            self.assertIsNone(viewer.get_status().last_error)
            from jsblab.viewer.viser.term_plotter import ViserTermPlotter

            self.assertIsInstance(viewer._panel._plotter, ViserTermPlotter)
            self.assertIsNotNone(viewer._panel._position_panel)
            self.assertEqual(viewer._display_mode, "Attitude")
            np.testing.assert_array_equal(viewer._scene._aircraft.position, np.zeros(3))
            self.assertFalse(viewer._scene._grid.visible)
            roll = viewer._panel._widgets[("Attitude", "Roll")]
            self.assertIsInstance(roll.value_handle, viser.GuiNumberHandle)
            self.assertTrue(roll.value_handle.disabled)
            fuel = viewer._panel._widgets[("Energy", "Tank contents [1]")]
            self.assertIsNotNone(fuel.range_handle)
            self.assertAlmostEqual(
                fuel.range_handle.value,
                100
                * float(
                    wrapped.unwrapped.runtime.model.layout.view(
                        wrapped.unwrapped.sim.read_state().systems,
                        wrapped.unwrapped.runtime.model.fuel_name,
                    )[0, 0]
                )
                / float(wrapped.unwrapped.runtime.model.tanks.capacity[0, 0]),
                places=4,
            )
            self.assertIsInstance(viewer._panel._position_panel, viser.PanelHandle)
            self.assertEqual(len(viewer._panel._spatial.panels), 2)
            self.assertIs(viewer._panel._spatial.trail, viewer._scene.trail)
            viewer._panel.refresh_trajectory(force=True)
            plot2, plot3 = viewer._panel._spatial.plots
            self.assertIsInstance(plot2, viser.GuiPlotlyHandle)
            self.assertIsInstance(plot3, viser.GuiPlotlyHandle)
            self.assertEqual(plot2.figure.data[0].type, "scatter")
            self.assertEqual(plot3.figure.data[0].type, "scatter3d")
            expected_points = np.array(viewer._scene.trail.points)
            np.testing.assert_allclose(plot2.figure.data[0].x, expected_points[:, 0])
            np.testing.assert_allclose(plot2.figure.data[0].y, expected_points[:, 1])
            np.testing.assert_allclose(plot3.figure.data[0].z, expected_points[:, 2])
            self.assertTrue(
                all(state.enabled for state in viewer._panel._plotter._terms.values())
            )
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
            self.assertEqual(len(viewer._scene.trail.points), 1)
            self.assertEqual(len(viewer._panel._spatial.plots[0].figure.data[0].x), 1)
            with self.assertRaises(ValueError):
                viewer._panel._plotter.set_enabled(["unknown flight signal"])
            for name in ("mujoco", "mujoco_warp", "warp", "mjviser"):
                self.assertNotIn(name, sys.modules)
            viewer.request_action("CUSTOM", ("env", 1))
            viewer._process_actions()
            viewer.sync_env_to_viewer()
            self.assertEqual(viewer._scene.trail.key[0], 1)
            self.assertEqual(len(viewer._scene.trail.points), 1)
        finally:
            viewer.close()
            server.stop()
            wrapped.close()


if __name__ == "__main__":
    unittest.main()
