"""VIS-019–023, TST-410/411/413/415. Signal and Viser transport checks."""

import json
import unittest
from html import unescape
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from jsblab.analysis.signals import SignalHistory, sample_signals
from jsblab.analysis.viser import LiveAnalysis
from jsblab.viewer.flight_telemetry import FlightTelemetry, Reading
from jsblab.viewer.viewer_config import ViewerConfig


class AnalysisTests(unittest.TestCase):
    def test_task_channels_use_current_buffers_and_optional_labels(self):
        cfg = ViewerConfig(
            signal_names={"Targets/airspeed": (("Requested speed", "m/s"),)}
        )
        env = SimpleNamespace(
            cfg=SimpleNamespace(viewer=cfg),
            obs_buf={
                "pilot": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, float("nan")]]),
                "sensor": {
                    "range": torch.tensor([[7.0], [8.0]]),
                    "image": torch.zeros(2, 32, 32),
                },
            },
            observation_manager=SimpleNamespace(
                active_terms={"pilot": ["error", "rates"]},
                group_obs_term_dim={"pilot": [(1,), (2,)]},
            ),
            command_manager=Mock(active_terms=["airspeed"]),
            episode_length_buf=torch.tensor([0, 1]),
            reward_buf=torch.tensor([0.0, 7.0]),
            reward_manager=Mock(),
            metrics_manager=Mock(),
        )
        env.command_manager.get_command.return_value = torch.tensor([[20.0], [30.0]])
        env.reward_manager.get_active_iterable_terms.return_value = [
            ("distance", [2.0])
        ]
        env.metrics_manager.get_active_iterable_terms.return_value = [
            ("velocity", [3.0, 4.0])
        ]
        frame = FlightTelemetry(
            (1, 2, 3),
            {
                "Identity": {"Episode simulation time": Reading(0.6, "s")},
                "Attitude": {"Body p / q / r": Reading((1.0, 2.0, 3.0), "deg/s")},
            },
            [{"name": "motor", "input": 2.0, "command": 1.0, "clipped": True}],
        )
        with patch("jsblab.analysis.signals.read_flight_telemetry", return_value=frame):
            key, values = sample_signals(env, 1)
            env.episode_length_buf[1] = 0
            env.obs_buf["pilot"][1, 0] = 42.0
            _, reset = sample_signals(env, 1)
        self.assertEqual(key, frame.key)
        self.assertEqual(values["Attitude", "Body q", "deg/s"], 2.0)
        self.assertEqual(values["Observations", "pilot/error", ""], 4.0)
        self.assertEqual(reset["Observations", "pilot/error", ""], 42.0)
        self.assertEqual(values["Observations", "pilot/rates [1]", ""], 5.0)
        self.assertIsNone(values["Observations", "pilot/rates [2]", ""])
        self.assertEqual(values["Observations", "sensor/range", ""], 8.0)
        self.assertFalse(any("image" in name for _, name, _ in values))
        self.assertEqual(values["Targets", "Requested speed", "m/s"], 30.0)
        self.assertEqual(values["Reward", "Total reward", ""], 7.0)
        self.assertEqual(values["Reward rates", "distance", ""], 2.0)
        self.assertEqual(values["Metrics", "velocity [2]", ""], 4.0)
        self.assertEqual(values["Actions", "motor", ""], 2.0)
        self.assertEqual(values["Processed actions", "motor", ""], 1.0)
        self.assertEqual(values["Clipping", "motor", ""], 1.0)
        self.assertEqual(
            {group for group, _, _ in reset}, {"Attitude", "Observations", "Targets"}
        )
        env.reward_manager.get_active_iterable_terms.assert_called_once_with(1)
        env.metrics_manager.get_active_iterable_terms.assert_called_once_with(1)

    def test_independent_cursors_overflow_and_auto_reset(self):
        history = SignalHistory(2)
        x, y = ("Sensor", "X", "m"), ("Sensor", "Y", "m")
        history.append((0, 0, 0), 0.0, {x: 1.0, y: None})
        history.append((0, 0, 0), 0.0, {x: 2.0})
        self.assertEqual(history.snapshot()["columns"], [x])
        self.assertEqual(history.snapshot(1)["rows"], [])
        history.append((0, 0, 1), 0.2, {y: 3.0})
        self.assertEqual(history.snapshot(1)["rows"], [(2, 0.2, [None, 3.0])])
        history.append((0, 0, 2), 0.4, {x: 4.0})
        self.assertTrue(history.snapshot(1)["replace"])
        self.assertEqual(len(history.snapshot(1)["rows"]), 2)
        self.assertFalse(history.snapshot(2)["replace"])
        history.append((0, 1, 3), 0.6, {x: 5.0})
        packet = history.snapshot(3)
        self.assertFalse(packet["replace"])
        self.assertEqual(packet["columns"], [x, y])
        self.assertEqual(packet["rows"], [(4, 0.6, [5.0, None])])
        self.assertEqual(packet["resets"], [4])
        self.assertEqual(history.snapshot()["rows"][0][1], 0.4)
        self.assertEqual(packet["episode"], 1)
        history.append((0, 1, 4), 0.8, {})
        history.append((0, 1, 5), 1.0, {})
        self.assertEqual(history.snapshot()["resets"], [])

    def test_comparisons_reference_existing_channels_by_path_and_unit(self):
        target = ("Targets", "Set speed", "m/s")
        feedback = ("Air", "Speed", "m/s")
        error = ("Metrics", "Deviation", "m/s")
        config = {
            "Speed": ("Targets/Set speed", "Air/Speed", "Metrics/Deviation"),
            "Wrong units": ("Targets/Set speed", "Observations/Speed"),
            "Missing": ("Targets/Set speed", "Air/Unavailable"),
        }
        history = SignalHistory(8, config)
        history.append((0, 0, 0), 0, {target: 42, ("Observations", "Speed", "kt"): 80})
        self.assertEqual(history.snapshot()["comparisons"], [])
        history.append((0, 0, 1), 1, {target: 42, feedback: 40})
        pair = {"title": "Speed", "target": 0, "feedback": 2, "error": None}
        self.assertEqual(history.snapshot()["comparisons"], [pair])
        history.append((0, 0, 2), 2, {target: 42, feedback: 41, error: -1})
        packet = history.snapshot()
        self.assertEqual(packet["comparisons"], [dict(pair, error=3)])
        self.assertEqual(len(packet["columns"]), 4)
        self.assertEqual(packet["rows"][-1][2], [42, None, 41, -1])
        history.append((1, 0, 2), 2, {target: 42, feedback: 39})
        self.assertEqual(history.snapshot()["comparisons"], packet["comparisons"])
        self.assertIsNone(history.snapshot()["rows"][0][2][3])

    def test_embedded_workspace_no_secondary_server(self):
        gui = Mock()
        gui.add_html.side_effect = lambda content: Mock(content=content)
        service = LiveAnalysis(gui, 10)
        page = unescape(service._page.content)
        self.assertIn("srcdoc=", page)
        self.assertIn('role="separator"', page)
        self.assertIn("Live Analysis", page)
        self.assertIn("setPointerCapture", page)
        self.assertNotIn("fetch(", page)
        self.assertNotIn("http://", page)
        self.assertNotRegex(page, r"[\u4e00-\u9fff]")
        self.assertNotIn("__signals.js__", page)
        self.assertNotIn("__style.css__", page)

        def data(handle):
            return json.loads(
                unescape(handle.content.split(">", 1)[1].split("<", 1)[0])
            )

        env = SimpleNamespace(common_step_counter=0, step_dt=0.2)

        def sample(env, index):
            step = env.common_step_counter
            return (index, 1, step), {("Flight", "<Pitch>", "deg"): step}

        with patch("jsblab.analysis.viser.sample_signals", side_effect=sample) as read:
            service.update(env, 0, True)
            self.assertTrue(data(service._meta)["paused"])
            service.update(env, 0, False)
            self.assertFalse(data(service._meta)["paused"])
            read.assert_called_once_with(env, 0)
            for step in range(1, 40):
                env.common_step_counter = step
                service.update(env, 0, False)
            # A new client sees the latest value of each Viser handle only.
            meta = data(service._meta)
            self.assertEqual(meta["comparisons"], [])
            self.assertNotIn("<Pitch>", service._meta.content)
            self.assertEqual(meta["columns"][0][1], "<Pitch>")
            self.assertEqual((meta["first"], meta["sequence"]), (31, 40))
            retained = sorted(
                row[0]
                for handle in service._blocks
                for row in data(handle)
                if row[0] >= meta["first"]
            )
            self.assertEqual(retained, list(range(31, 41)))
            service.update(env, 1, True)
            meta = data(service._meta)
            self.assertEqual((meta["env"], meta["first"]), (1, 41))
            self.assertEqual(sum(bool(h.content) for h in service._blocks), 1)

        self.assertEqual(page, unescape(service._page.content))
        service.close()
        for handle in [service._page, service._meta, *service._blocks]:
            handle.remove.assert_called_once_with()
