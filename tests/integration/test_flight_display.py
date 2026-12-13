"""VIS-008–010, TST-381–383: user-run display separation/native widget tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch
from jsblab.entity import PistonAircraftCfg
from jsblab.viewer.base import ViewerAction
from jsblab.viewer.flight import FlightViserViewer
from jsblab.viewer.flight_scene import FlightViserScene
from jsblab.viewer.flight_telemetry import Reading, display_bounds
from jsblab.viewer.flight_widgets import FlightReadingWidget
from jsblab.viewer.viewer_config import ViewerConfig
from jsbsim_torch import FlightState
from jsbsim_torch.math.rotation import from_euler


class NativeHandle:
    def __init__(self, **kwargs):
        self.value = kwargs.get("initial_value", 0.0)
        self.visible = kwargs.get("visible", True)
        self.disabled = kwargs.get("disabled", False)
        self.removed = False

    def remove(self):
        self.removed = True


class NativeGuiSpy:
    """Record public Viser component calls without a server or project rollout."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name not in {
            "add_number",
            "add_vector3",
            "add_text",
            "add_checkbox",
            "add_slider",
            "add_progress_bar",
        }:
            raise AttributeError(name)

        def add(*args, **kwargs):
            handle = NativeHandle(**kwargs)
            self.calls.append((name, args, kwargs, handle))
            return handle

        return add


class NativeWidgetTests(unittest.TestCase):
    def test_readonly_numbers_vectors_and_missing_values(self):
        gui = NativeGuiSpy()
        widget = FlightReadingWidget(gui, "Airspeed")
        widget.update(Reading(None, "m/s"))
        self.assertIsNone(widget.value_handle)
        self.assertEqual(widget.na.value, "N/A")
        widget.update(Reading(30.0, "m/s"))
        self.assertEqual(widget.value_handle.value, 30.0)
        self.assertTrue(widget.value_handle.disabled)
        widget.update(Reading(float("nan"), "m/s"))
        self.assertFalse(widget.value_handle.visible)
        self.assertTrue(widget.na.visible)
        vector = FlightReadingWidget(gui, "N / E / D")
        vector.update(Reading((1.0, 2.0, -3.0), "m"))
        self.assertEqual(gui.calls[-1][0], "add_vector3")
        self.assertTrue(vector.value_handle.disabled)
        vector.update(Reading((1.0, None, -3.0), "m"))
        self.assertFalse(vector.value_handle.visible)

    def test_slider_uses_only_declared_range_and_never_clamps_actual_reading(self):
        gui = NativeGuiSpy()
        widget = FlightReadingWidget(gui, "Command", "slider")
        widget.update(Reading(0.5, bounds=(-1.0, 1.0)))
        self.assertTrue(widget.range_handle.disabled)
        self.assertEqual(widget.range_handle.value, 0.5)
        widget.update(Reading(2.0, bounds=(-1.0, 1.0)))
        self.assertFalse(widget.range_handle.visible)
        self.assertEqual(widget.value_handle.value, 2.0)
        self.assertTrue(widget.na.visible)
        widget.update(Reading(0.5, bounds=(-float("inf"), float("inf"))))
        self.assertIsNone(widget.range_handle)
        self.assertEqual(widget.value_handle.value, 0.5)

    def test_ratio_uses_capacity_and_rebuilds_on_row_capacity_change(self):
        gui = NativeGuiSpy()
        widget = FlightReadingWidget(gui, "Tank contents", "ratio")
        widget.update(Reading(25.0, "kg", (0.0, 100.0)))
        self.assertEqual(gui.calls[-1][0], "add_progress_bar")
        first = widget.range_handle
        self.assertEqual(first.value, 25.0)
        widget.update(Reading(25.0, "kg", (0.0, 50.0)))
        self.assertTrue(first.removed)
        self.assertEqual(widget.range_handle.value, 50.0)
        widget.update(Reading(None, "kg", (0.0, 50.0)))
        self.assertFalse(widget.range_handle.visible)
        self.assertEqual(widget.na.value, "N/A")
        widget.update(Reading(25.0, "kg"))
        self.assertIsNone(widget.range_handle)
        self.assertEqual(widget.value_handle.value, 25.0)
        self.assertIsNone(display_bounds((1.0, 1.0)))
        self.assertIsNone(display_bounds((float("nan"), 1.0)))

    def test_false_is_valid_and_all_created_inputs_are_readonly(self):
        gui = NativeGuiSpy()
        widget = FlightReadingWidget(gui, "Clipped")
        widget.update(Reading(False))
        self.assertFalse(widget.value_handle.value)
        self.assertTrue(widget.value_handle.visible)
        self.assertFalse(widget.na.visible)
        self.assertTrue(all(kwargs.get("disabled") for _, _, kwargs, _ in gui.calls))
        widget.remove()
        self.assertTrue(widget.value_handle.removed)
        self.assertTrue(widget.na.removed)

    def test_piston_capacity_metadata_is_selected_per_row(self):
        runtime = SimpleNamespace(
            model=SimpleNamespace(
                tanks=SimpleNamespace(
                    capacity=torch.tensor([[100.0, 50.0], [60.0, 120.0]])
                )
            )
        )
        cfg = PistonAircraftCfg(aircraft="catalog-entry")
        bounds = cfg.get_telemetry_bounds(runtime, 1)
        self.assertEqual(bounds[("Energy", "Tank contents [1]")], (0.0, 60.0))
        self.assertEqual(bounds[("Energy", "Tank contents [2]")], (0.0, 120.0))


class SeparatedSceneTests(unittest.TestCase):
    def test_attitude_has_fixed_origin_and_no_trail_while_world_history_is_retained(
        self,
    ):
        server = MagicMock()
        server.scene.add_frame.side_effect = lambda *args, **kwargs: MagicMock()
        cfg = ViewerConfig(trail_max_points=3)
        scene = FlightViserScene(server, cfg)
        state = FlightState.zeros(1)
        state.quaternion[:] = from_euler(torch.tensor([[0.3, -0.2, 0.7]]))
        env = SimpleNamespace(
            sim=SimpleNamespace(
                read_state=MagicMock(return_value=state), step=MagicMock()
            ),
            runtime=SimpleNamespace(episodes=torch.tensor([0])),
            common_step_counter=0,
        )
        for step in range(5):
            env.common_step_counter = step
            state.position_ned[:] = torch.tensor([[1e6 + step * 1000.0, 2e6, -1500.0]])
            scene.sample(env, 0)
            scene.update_trail()
        original = state.data.clone()
        np.testing.assert_array_equal(scene._aircraft.position, np.zeros(3))
        server.scene.add_line_segments.assert_not_called()
        self.assertEqual(len(scene.trail.points), 3)
        attitude = scene._aircraft.wxyz.copy()
        scene.set_mode("Trajectory")
        scene.update_trail()
        np.testing.assert_array_equal(scene._aircraft.position, scene.position)
        np.testing.assert_array_equal(scene._aircraft.wxyz, attitude)
        self.assertTrue(scene._grid.visible)
        self.assertFalse(scene._attitude_axes.visible)
        server.scene.add_line_segments.assert_called_once()
        scene.set_mode("Attitude")
        np.testing.assert_array_equal(scene._aircraft.position, np.zeros(3))
        self.assertFalse(scene._trail_handle.visible)
        self.assertTrue(scene._attitude_axes.visible)
        torch.testing.assert_close(state.data, original, rtol=0, atol=0)
        env.sim.step.assert_not_called()
        scene.clear()
        self.assertEqual(len(scene.trail.points), 0)
        self.assertIsNone(scene._trail_handle)

    def test_camera_modes_preserve_independent_offsets_and_pose_ignores_flight_extent(
        self,
    ):
        cfg = ViewerConfig(distance=80.0, attitude_distance=20.0)
        env = SimpleNamespace(cfg=SimpleNamespace(viewer=cfg), num_envs=1)
        viewer = FlightViserViewer(env, lambda obs: None)
        camera = SimpleNamespace(position=np.zeros(3), look_at=np.zeros(3))
        viewer._server = MagicMock()
        viewer._server.get_clients.return_value = {1: SimpleNamespace(camera=camera)}
        viewer._scene = SimpleNamespace(
            position=np.array([1e6, 2e6, 1500.0]), set_mode=MagicMock()
        )
        viewer._sync_cameras()
        self.assertAlmostEqual(np.linalg.norm(camera.position - camera.look_at), 20.0)
        camera.position += np.array([2.0, 3.0, 4.0])  # User orbit.
        pose_camera = camera.position.copy()
        viewer._scene.position += 1e8
        viewer._sync_cameras()
        np.testing.assert_array_equal(camera.position, pose_camera)
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("mode", "Trajectory"))
        viewer._sync_cameras()
        self.assertAlmostEqual(
            np.linalg.norm(camera.position - camera.look_at), 80.0, places=5
        )
        camera.position += np.array([5.0, 6.0, 7.0])
        trajectory_offset = camera.position - viewer._scene.position
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("mode", "Attitude"))
        viewer._sync_cameras()
        np.testing.assert_allclose(camera.position, pose_camera)
        viewer._scene.position += 1000.0
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("mode", "Trajectory"))
        viewer._sync_cameras()
        np.testing.assert_allclose(
            camera.position - viewer._scene.position, trajectory_offset
        )
        viewer._handle_custom_action(ViewerAction.CUSTOM, ("view", "Top"))
        self.assertEqual(viewer._camera_view, "Top")


if __name__ == "__main__":
    unittest.main()
