"""VIS-011/012, TST-385–387: user-run Plotly trajectory checks, no training."""

import importlib.util
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from jsblab.viewer.flight_scene import FlightTrail
from jsblab.viewer.flight_trajectory import SpatialTrajectoryPanels, trajectory_figures


class PublicGuiHandle:
    def __init__(self, figure=None):
        self.figure = figure
        self.removals = 0
        self.callback = None
        self.events = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def dock_left(self):
        self.events.append("left")

    def dock_below(self, anchor):
        self.events.append(("below", anchor))

    def set_width(self, width):
        self.events.append(("width", width))

    def add_tab(self, label):
        self.events.append(("tab", label))
        return self

    def on_click(self, callback):
        self.callback = callback
        return callback

    def remove(self):
        self.removals += 1


class PublicGuiSpy:
    def __init__(self):
        self.panels, self.plots, self.buttons = [], [], []

    def add_panel(self):
        handle = PublicGuiHandle()
        self.panels.append(handle)
        return handle

    def add_markdown(self, content):
        return PublicGuiHandle()

    def add_button(self, label):
        handle = PublicGuiHandle()
        self.buttons.append(handle)
        return handle

    def add_plotly(self, figure, **kwargs):
        handle = PublicGuiHandle(figure)
        self.plots.append(handle)
        return handle


@unittest.skipUnless(
    importlib.util.find_spec("plotly"), "Install jsblab[viewer] for spatial plots"
)
class SpatialFigureTests(unittest.TestCase):
    def test_chronological_loop_coordinates_and_current_point(self):
        # East revisits and decreases: sorting by x would corrupt this path.
        points = np.array(
            [[0.0, 0.0, 10.0], [5.0, 2.0, 12.0], [0.0, 4.0, 9.0], [-2.0, 1.0, 11.0]]
        )
        two, three = trajectory_figures(
            points, revision_2d="row0-episode1", revision_3d="row0-episode1"
        )
        self.assertEqual(two.data[0].type, "scatter")
        self.assertEqual(three.data[0].type, "scatter3d")
        np.testing.assert_array_equal(two.data[0].x, points[:, 0])
        np.testing.assert_array_equal(two.data[0].y, points[:, 1])
        np.testing.assert_array_equal(three.data[0].z, points[:, 2])
        self.assertEqual(list(two.data[2].x), [-2.0])
        self.assertEqual(list(three.data[2].z), [11.0])
        self.assertIn("retained", two.data[1].name.lower())
        self.assertEqual(two.layout.yaxis.scaleanchor, "x")
        self.assertEqual(two.layout.yaxis.scaleratio, 1)
        self.assertEqual(three.layout.scene.aspectmode, "data")
        self.assertIn("NED origin", three.layout.scene.zaxis.title.text)
        self.assertEqual(two.layout.xaxis.uirevision, "row0-episode1")
        self.assertEqual(three.layout.scene.uirevision, "row0-episode1")
        root = os.environ.get("JSBLAB_VERIFY_DIR")
        if root:
            two.write_json(str(Path(root) / "trajectory-2d.plotly.json"))
            three.write_json(str(Path(root) / "trajectory-3d.plotly.json"))

    def test_empty_singleton_and_invalid_positions(self):
        for points in ([], [[1.0, 2.0, 3.0]]):
            two, three = trajectory_figures(points)
            self.assertEqual(len(two.data[0].x), len(points))
            self.assertEqual(len(three.data[2].z), len(points))
            json.loads(two.to_json())
            json.loads(three.to_json())
        for points in ([[1.0, 2.0]], [[1.0, 2.0, float("nan")]], np.empty((2, 0))):
            with self.assertRaisesRegex(ValueError, "finite ENU"):
                trajectory_figures(points)

    def test_retained_marker_is_not_claimed_as_episode_start(self):
        trail = FlightTrail(2)
        for step in range(4):
            trail.append([step, step * 2, 5.0], key=(0, 0), step=step)
        before = np.array(trail.points).copy()
        two, _ = trajectory_figures(list(trail.points))
        self.assertEqual(list(two.data[0].x), [2.0, 3.0])
        self.assertEqual(list(two.data[1].x), [2.0])
        np.testing.assert_array_equal(np.array(trail.points), before)


@unittest.skipUnless(
    importlib.util.find_spec("plotly"), "Install jsblab[viewer] for spatial plots"
)
class SpatialPanelTests(unittest.TestCase):
    def setup_panel(self, hz=2.0):
        gui = PublicGuiSpy()
        trail = FlightTrail(4)
        panel = SpatialTrajectoryPanels(SimpleNamespace(gui=gui), trail, refresh_hz=hz)
        panel.setup()
        self.addCleanup(panel.close)
        return panel, gui, trail

    def test_existing_panels_plotly_and_throttled_render_keep_all_samples(self):
        panel, gui, trail = self.setup_panel()
        self.assertEqual(len(gui.panels), 2)
        self.assertIn("left", gui.panels[0].events)
        self.assertIn(("below", gui.panels[0]), gui.panels[1].events)
        trail.append([1.0, 2.0, 3.0], key=(0, 0), step=0)
        with patch("jsblab.viewer.flight_trajectory.time.monotonic", return_value=10.0):
            self.assertTrue(panel.refresh())
        first = gui.plots[0].figure
        trail.append([2.0, 3.0, 4.0], key=(0, 0), step=1)
        with patch("jsblab.viewer.flight_trajectory.time.monotonic", return_value=10.1):
            self.assertFalse(panel.refresh())
        self.assertIs(gui.plots[0].figure, first)
        self.assertEqual(len(trail.points), 2)
        with patch("jsblab.viewer.flight_trajectory.time.monotonic", return_value=10.5):
            self.assertTrue(panel.refresh())
        self.assertEqual(list(gui.plots[0].figure.data[0].x), [1.0, 2.0])
        self.assertEqual(
            gui.plots[0].figure.layout.xaxis.uirevision, first.layout.xaxis.uirevision
        )

    def test_reset_selection_and_clear_do_not_join_episodes_or_wait_for_throttle(self):
        panel, gui, trail = self.setup_panel()
        with patch("jsblab.viewer.flight_trajectory.time.monotonic", return_value=5.0):
            trail.append([1.0, 2.0, 3.0], key=(0, 0), step=0)
            panel.refresh()
            previous = gui.plots[0].figure.layout.xaxis.uirevision
            trail.append([10.0, 20.0, 30.0], key=(0, 1), step=0)
            self.assertTrue(panel.refresh())
            self.assertNotEqual(gui.plots[0].figure.layout.xaxis.uirevision, previous)
            self.assertEqual(list(gui.plots[0].figure.data[0].x), [10.0])
            trail.append([100.0, 200.0, 300.0], key=(1, 0), step=0)
            self.assertTrue(panel.refresh())
            self.assertEqual(list(gui.plots[1].figure.data[0].z), [300.0])
            previous = gui.plots[0].figure.layout.xaxis.uirevision
            trail.clear()
            trail.append([100.0, 200.0, 300.0], key=(1, 0), step=0)
            self.assertTrue(panel.refresh())
            self.assertNotEqual(gui.plots[0].figure.layout.xaxis.uirevision, previous)

    def test_fit_actions_are_queued_per_plot_and_cleanup_is_idempotent(self):
        panel, gui, trail = self.setup_panel()
        trail.append([1.0, 2.0, 3.0], key=(0, 0), step=0)
        panel.refresh()
        first_2d, first_3d = gui.plots[0].figure, gui.plots[1].figure
        gui.buttons[0].callback(None)
        self.assertIs(gui.plots[0].figure, first_2d)
        panel.refresh()
        self.assertNotEqual(
            gui.plots[0].figure.layout.xaxis.uirevision,
            first_2d.layout.xaxis.uirevision,
        )
        self.assertEqual(
            gui.plots[1].figure.layout.scene.uirevision,
            first_3d.layout.scene.uirevision,
        )
        panel.close()
        panel.close()
        self.assertTrue(all(item.removals == 1 for item in [*gui.panels, *gui.plots]))

    def test_invalid_refresh_frequency_is_rejected(self):
        for hz in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                SpatialTrajectoryPanels(None, FlightTrail(2), refresh_hz=hz)


if __name__ == "__main__":
    unittest.main()
