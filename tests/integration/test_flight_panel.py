"""VIS-005–007, TST-376–378. User-run common panel checks, no PPO updates."""

import importlib.util
import json
import math
import unittest
from contextlib import ExitStack
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from jsblab.envs import ManagerBasedRlEnv
from jsblab.tasks.registry import load_env_cfg
from jsblab.viewer.flight_panel import FlightPanel, display_value, reading_table
from jsblab.viewer.flight_telemetry import (
    FlightTelemetry,
    Reading,
    read_flight_telemetry,
)
from jsblab.viewer.viewer_config import FlightTelemetryChannelCfg
from jsbsim_torch.dynamics.wind import WindField
from jsbsim_torch.math.rotation import from_euler

TASK = "Jsblab-Heading-C172P"


class ForbiddenTaskRead:
    def __getattribute__(self, name):
        raise AssertionError(f"Common panel accessed a task manager: {name}")


class TelemetryTests(unittest.TestCase):
    def environment(self, modify=None):
        cfg = load_env_cfg(TASK, play=True)
        cfg.scene.num_envs = 2
        if modify:
            modify(cfg)
        env = ManagerBasedRlEnv(cfg, "cpu")
        env.reset()
        self.addCleanup(env.close)
        return env

    @unittest.skipUnless(
        importlib.util.find_spec("viser") and importlib.util.find_spec("plotly"),
        "Install jsblab[viewer] for the standalone panel fixture",
    )
    def test_standalone_panel_widgets_and_plots(self):
        """Keep panel coverage independent of the playback-only viewer (VIS-018)."""
        import viser
        from jsblab.viewer.viser.term_plotter import ViserTermPlotter

        env = self.environment()
        server = viser.ViserServer(host="127.0.0.1", port=0, label="jsblab-panel-test")
        self.addCleanup(server.stop)
        panel = FlightPanel(server, env, 10)
        self.addCleanup(panel.close)
        panel.setup_tabs(server.gui.add_tab_group())
        panel.update(0)
        env.step(torch.zeros((2, env.num_actions)))
        panel.update(0)
        self.assertIsInstance(panel._plotter, ViserTermPlotter)
        self.assertTrue(all(state.enabled for state in panel._plotter._terms.values()))
        roll = panel._widgets[("Attitude", "Roll")]
        self.assertIsInstance(roll.value_handle, viser.GuiNumberHandle)
        self.assertTrue(roll.value_handle.disabled)
        fuel = panel._widgets[("Energy", "Tank contents [1]")]
        model = env.runtime.model
        contents = model.layout.view(env.sim.read_state().systems, model.fuel_name)
        self.assertAlmostEqual(
            fuel.range_handle.value,
            100 * float(contents[0, 0]) / float(model.tanks.capacity[0, 0]),
            places=4,
        )
        self.assertIsInstance(panel._position_panel, viser.PanelHandle)
        self.assertEqual(len(panel._spatial.panels), 2)
        self.assertIs(panel._spatial.trail, panel._trail)
        panel.refresh_trajectory(force=True)
        plot2, plot3 = panel._spatial.plots
        self.assertIsInstance(plot2, viser.GuiPlotlyHandle)
        self.assertIsInstance(plot3, viser.GuiPlotlyHandle)
        self.assertEqual(plot2.figure.data[0].type, "scatter")
        self.assertEqual(plot3.figure.data[0].type, "scatter3d")
        points = np.array(panel._trail.points)
        np.testing.assert_allclose(plot2.figure.data[0].x, points[:, 0])
        np.testing.assert_allclose(plot2.figure.data[0].y, points[:, 1])
        np.testing.assert_allclose(plot3.figure.data[0].z, points[:, 2])
        env.reset()
        panel.update(0)
        panel.refresh_trajectory(force=True)
        self.assertEqual(len(plot2.figure.data[0].x), 1)
        with self.assertRaises(ValueError):
            panel._plotter.set_enabled(["unknown flight signal"])

    def test_pure_selected_readback_avoids_task_managers(self):
        env = self.environment()
        before = env.runtime.state_dict()
        rng = torch.random.get_rng_state().clone()
        with ExitStack() as stack:
            for name in (
                "command_manager",
                "reward_manager",
                "observation_manager",
                "recorder_manager",
            ):
                stack.enter_context(patch.object(env, name, ForbiddenTaskRead()))
            frame = read_flight_telemetry(env, 1)
        after = env.runtime.state_dict()
        for key, value in before["simulation"].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    value, after["simulation"][key], rtol=0, atol=0
                )
            else:
                self.assertEqual(value, after["simulation"][key])
        torch.testing.assert_close(
            before["episodes"], after["episodes"], rtol=0, atol=0
        )
        torch.testing.assert_close(rng, torch.random.get_rng_state(), rtol=0, atol=0)
        self.assertEqual(frame.groups["Identity"]["Environment"].value, 1)
        self.assertEqual(frame.groups["Identity"]["Aircraft"].value, "c172p")
        self.assertFalse(frame.actions)  # Initial state is not a previous action.
        json.dumps(asdict(frame), allow_nan=False)

    def test_heading_track_airspeed_and_altitude_datums_are_distinct(self):
        env = self.environment()
        state = env.sim.read_state([0])
        state.position_ned[:] = torch.tensor([[10.0, 20.0, -100.0]])
        state.velocity_body[:] = torch.tensor([[30.0, 5.0, -2.0]])
        state.quaternion[:] = from_euler(torch.tensor([[0.0, 0.0, math.pi / 2]]))
        env.reset(env_ids=[0], options={"state": state})
        env.runtime.environment.origin[:] = 200.0
        env.runtime.environment.terrain[:] = 50.0
        env.runtime.environment.wind = WindField(
            torch.tensor([[0.0, 10.0, 0.0], [0.0, 10.0, 0.0]])
        )
        frame = read_flight_telemetry(env, 0)
        motion, attitude = (
            frame.groups["Position and velocity"],
            frame.groups["Attitude"],
        )
        self.assertAlmostEqual(attitude["Heading (nose)"].value, 90.0, places=4)
        self.assertGreater(abs(motion["Ground track"].value - 90.0), 1.0)
        self.assertAlmostEqual(motion["Height above NED origin"].value, 100.0)
        self.assertAlmostEqual(motion["Altitude MSL"].value, 300.0)
        self.assertAlmostEqual(motion["Height AGL (configured terrain)"].value, 250.0)
        self.assertGreater(
            abs(
                motion["True airspeed"].value
                - motion["Ground speed (horizontal)"].value
            ),
            1.0,
        )
        self.assertAlmostEqual(motion["CG climb rate"].value, 2.0, places=4)

    def test_low_speed_and_missing_feedback_are_unavailable(self):
        env = self.environment()
        state = env.sim.read_state([0])
        state.velocity_body.zero_()
        env.reset(env_ids=[0], options={"state": state})
        frame = read_flight_telemetry(env, 0)
        self.assertIsNone(frame.groups["Environment"]["Angle of attack"].value)
        self.assertIsNone(frame.groups["Environment"]["Sideslip"].value)
        self.assertIsNone(frame.groups["Position and velocity"]["Ground track"].value)
        self.assertEqual(
            frame.groups["Position and velocity"]["True airspeed"].value, 0.0
        )
        self.assertFalse(frame.groups["Actuators"])
        self.assertIsNone(frame.groups["Propulsion"]["Thrust"].value)
        self.assertIsNone(frame.groups["Dynamics"]["Contact state"].value)

    def test_aircraft_owned_rotor_fuel_and_missing_channel_bindings(self):
        def configure(cfg):
            cfg.scene.entities["aircraft"].telemetry_channels = (
                FlightTelemetryChannelCfg(
                    name="Unavailable sensor",
                    field="not-exported",
                    unit="N",
                    group="Dynamics",
                ),
            )

        env = self.environment(configure)
        frame = read_flight_telemetry(env, 0)
        self.assertGreater(
            frame.groups["Propulsion"]["Absolute rotor speed [1]"].value, 0.0
        )
        energy = frame.groups["Energy"]
        self.assertGreater(energy["Tank contents [1]"].value, 0.0)
        self.assertEqual(
            energy["Tank contents [1]"].bounds,
            (0.0, float(env.runtime.model.tanks.capacity[0, 0])),
        )
        self.assertEqual(energy["Held tank fuel flow [1]"].unit, "kg/s")
        self.assertIsNone(frame.groups["Dynamics"]["Unavailable sensor"].value)
        self.assertGreater(frame.groups["Mass"]["Gross mass"].value, 0.0)

    def test_actions_report_affine_processing_and_clipping_without_claiming_feedback(
        self,
    ):
        def configure(cfg):
            cfg.actions["surfaces"].scale = 2.0
            cfg.actions["surfaces"].offset = 0.1

        env = self.environment(configure)
        env.action_manager.process_action(
            torch.tensor([[1.5, 0.1, -2.0], [0.0, 0.0, 0.0]])
        )
        env.action_manager.apply_action()
        env.episode_length_buf[0] = 1
        frame = read_flight_telemetry(env, 0)
        self.assertEqual(len(frame.actions), 3)
        self.assertEqual(frame.actions[0]["bounds"], (-1.0, 1.0))
        self.assertAlmostEqual(frame.actions[1]["command"], 0.3, places=6)
        self.assertEqual(
            [item["clipped"] for item in frame.actions], [True, False, True]
        )
        self.assertFalse(frame.groups["Actuators"])
        env.reset(env_ids=[0])
        reset_frame = read_flight_telemetry(env, 0)
        self.assertFalse(reset_frame.actions)
        self.assertNotEqual(frame.key[:2], reset_frame.key[:2])

    def test_missing_optional_readers_never_assume_still_air(self):
        env = self.environment()
        with (
            patch.object(env.runtime, "sample_environment", None),
            patch.object(env.sim, "read_mass_sample", None),
        ):
            frame = read_flight_telemetry(env, 0)
        self.assertIsNone(frame.groups["Position and velocity"]["True airspeed"].value)
        self.assertIsNone(frame.groups["Position and velocity"]["Altitude MSL"].value)
        self.assertIsNone(frame.groups["Mass"]["Gross mass"].value)
        self.assertIsNotNone(
            frame.groups["Position and velocity"]["Ground speed (horizontal)"].value
        )


class PanelLifecycleTests(unittest.TestCase):
    def test_updates_once_per_control_sample_and_clears_on_episode_or_row_change(self):
        env = SimpleNamespace(
            runtime=SimpleNamespace(episodes=torch.tensor([0, 0])),
            common_step_counter=0,
        )
        panel = FlightPanel(MagicMock(), env, 3)
        panel._plotter, panel._actions = MagicMock(), MagicMock()
        panel._tables = {"Identity": MagicMock()}

        def frame(_env, idx):
            return FlightTelemetry(
                (idx, int(env.runtime.episodes[idx]), env.common_step_counter),
                {"Identity": {"Env": Reading(idx)}},
                history={"North (m)": 1.0},
            )

        with patch(
            "jsblab.viewer.flight_panel.read_flight_telemetry", side_effect=frame
        ) as reader:
            panel.update(0)
            panel.update(0)
            self.assertEqual(reader.call_count, 1)
            env.common_step_counter += 1
            panel.update(0)
            self.assertEqual(reader.call_count, 2)
            env.runtime.episodes[0] += 1
            panel.update(0)
            self.assertEqual(panel._plotter.clear_histories.call_count, 1)
            panel.update(1)
            self.assertEqual(panel._plotter.clear_histories.call_count, 2)
        panel.close()
        self.assertIsNone(panel._plotter)

    def test_html_escapes_names_values_units_and_formats_missing_data(self):
        content = reading_table(
            {
                "<name>": Reading("<script>", "<unit>"),
                "Unknown": Reading(),
                "Bad": Reading(float("nan")),
            }
        )
        self.assertNotIn("<script>", content)
        self.assertIn("&lt;script&gt;", content)
        self.assertIn("&lt;name&gt;", content)
        self.assertIn("&lt;unit&gt;", content)
        self.assertIn("N/A", content)
        self.assertEqual(display_value((1.0, None)), "1.000 / N/A")
        with self.assertRaises(ValueError):
            FlightPanel(MagicMock(), None, 0)


if __name__ == "__main__":
    unittest.main()
