# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Flight adaptation of mjlab/viewer/viser/overlays.py (VIS-005–007).

Reuse tabs/folders and ViserTermPlotter's selector, bounded history, lazy plot
creation and cleanup. Replace reward/metric managers with native flight reads.
TST-376–379; no task panel or task-term evaluation is instantiated.
"""

import html
import math
from dataclasses import asdict

import numpy as np

from jsblab.viewer.flight_scene import FlightTrail
from jsblab.viewer.flight_telemetry import Reading, read_flight_telemetry, telemetry_key
from jsblab.viewer.flight_trajectory import SpatialTrajectoryPanels
from jsblab.viewer.flight_widgets import FlightReadingWidget

HISTORY_FIELDS = ("North (m)", "East (m)", "Local up (m)", "Ground speed (m/s)")


def display_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (tuple, list)):
        return " / ".join(display_value(item) for item in value)
    if isinstance(value, float):
        return f"{value:.3f}" if math.isfinite(value) else "N/A"
    return html.escape(str(value))


def reading_table(readings):
    if not readings:
        return "<p>N/A — no physical feedback channels registered.</p>"
    rows = "".join(
        f'<tr><td style="padding:3px 8px 3px 0">{html.escape(name)}</td>'
        f'<td style="padding:3px;overflow-wrap:anywhere">{display_value(item.value)}</td>'
        f'<td style="padding:3px;opacity:.7">{html.escape(item.unit)}</td></tr>'
        for name, item in readings.items()
    )
    return f'<table style="font-size:.85em;width:100%">{rows}</table>'


def action_table(actions):
    if not actions:
        return "<p>N/A — no action in the current episode yet.</p>"
    rows = "".join(
        f"<tr><td>{html.escape(item['name'])}</td>"
        f"<td>{display_value(item['input'])}</td><td>{display_value(item['command'])}</td>"
        f"<td>{display_value(item['clipped'])}</td></tr>"
        for item in actions
    )
    return (
        '<table style="font-size:.85em;width:100%"><tr><th>Channel</th>'
        "<th>Manager input</th><th>Command</th><th>Clipped</th></tr>"
        + rows
        + "</table>"
    )


class FlightPanel:
    def __init__(
        self, server, env, history_length, *, trail=None, trajectory_plot_hz=2.0
    ):
        if type(history_length) is not int or history_length < 2:
            raise ValueError("flight_history_length must be an integer >= 2")
        self.server, self.env = server, env
        self.history_length = history_length
        self.last_frame = None
        self._tables = {}
        self._plotter = None
        self._position_panel = None
        self._folders = {}
        self._empty = {}
        self._widgets = {}
        self._action_widgets = {}
        self._trail = FlightTrail(2000) if trail is None else trail
        self._owns_trail = trail is None
        self._trajectory_plot_hz = trajectory_plot_hz
        self._spatial = None

    def setup_tabs(self, tabs):
        # Import only the existing pure Viser plotter; no mjviser/MuJoCo import.
        from jsblab.viewer.viser.term_plotter import ViserTermPlotter

        with tabs.add_tab("Flight"):
            self.status = self.server.gui.add_markdown("")
            self._summary = self.server.gui.add_html("")
            with self.server.gui.add_folder("Identity", expand_by_default=False):
                self._tables["Identity"] = self.server.gui.add_html("")
            self._group("Attitude")
            self._group("Health")
            self._group("Position and velocity", expanded=False)
        with tabs.add_tab("Controls"):
            self.server.gui.add_markdown(
                "Manager input is after any wrapper clipping, before term scaling. "
                "Command is scaled/clipped input, not measured actuator response. "
                "Clipped means the term changed a requested value by limiting it."
            )
            self._action_folder = self.server.gui.add_folder("Current actions")
            with self.server.gui.add_folder("Action details", expand_by_default=False):
                self._actions = self.server.gui.add_html("")
            for name in ("Commands", "Actuators"):
                self._group(name)
        with tabs.add_tab("Systems"):
            for name in ("Environment", "Mass", "Propulsion", "Energy", "Dynamics"):
                self._group(name, expanded=name == "Energy")
            self.server.gui.add_markdown(
                "N/A means unavailable or undefined, not zero. "
                "Limits and stall warnings require declared aircraft envelope data."
            )
        with tabs.add_tab("History"):
            self.server.gui.add_markdown(
                "Auxiliary attribute histories, not spatial paths. "
                "X is relative control-sample index. Reset/selection clears history."
            )
            self._plotter = ViserTermPlotter(
                self.server,
                list(HISTORY_FIELDS),
                name="Flight",
                history_length=self.history_length,
            )
            self._plotter.set_enabled(list(HISTORY_FIELDS))
        self._spatial = SpatialTrajectoryPanels(
            self.server, self._trail, refresh_hz=self._trajectory_plot_hz
        )
        self._spatial.setup()
        # Keep the existing internal alias pointing at the primary position panel.
        self._position_panel = self._spatial.panels[0]

    def _group(self, name, expanded=True):
        folder = self.server.gui.add_folder(name, expand_by_default=expanded)
        self._folders[name] = folder
        with folder:
            self._empty[name] = self.server.gui.add_text(
                "Availability",
                initial_value="N/A — no feedback channels registered",
                disabled=True,
                visible=False,
            )

    def update(self, env_idx):
        key = telemetry_key(self.env, env_idx)
        if self.last_frame is not None and key == self.last_frame.key:
            return
        if self.last_frame is not None and key[:2] != self.last_frame.key[:2]:
            self.clear_histories()
        frame = read_flight_telemetry(self.env, env_idx)
        if self._owns_trail and all(
            name in frame.history for name in HISTORY_FIELDS[:3]
        ):
            self._trail.append(
                (
                    frame.history["East (m)"],
                    frame.history["North (m)"],
                    frame.history["Local up (m)"],
                ),
                key=frame.key[:2],
                step=frame.key[2],
            )
        if hasattr(self, "_summary"):
            self._summary.content = reading_table(
                {
                    name: item
                    for name, item in frame.groups["Identity"].items()
                    if name != "Model"
                }
            )
        for group, handle in self._tables.items():
            handle.content = reading_table(frame.groups[group])
        for group, folder in self._folders.items():
            readings = frame.groups[group]
            self._empty[group].visible = not readings
            with folder:
                for name, reading in readings.items():
                    key = (group, name)
                    if key not in self._widgets:
                        presentation = "ratio" if group == "Energy" else "number"
                        self._widgets[key] = FlightReadingWidget(
                            self.server.gui, name, presentation
                        )
                    self._widgets[key].update(reading)
            for key, widget in self._widgets.items():
                if key[0] == group and key[1] not in readings:
                    widget.update(Reading())
        self._actions.content = action_table(frame.actions)
        if hasattr(self, "_action_folder"):
            self._update_actions(frame.actions)
        if self._plotter is not None:
            self._plotter.update_env_idx(env_idx)
            self._plotter.update(
                [(name, np.array([value])) for name, value in frame.history.items()]
            )
        self.last_frame = frame

    def _update_actions(self, actions):
        seen = set()
        for item in actions:
            name = item["name"]
            seen.add(name)
            if name not in self._action_widgets:
                with self._action_folder:
                    folder = self.server.gui.add_folder(name)
                with folder:
                    self._action_widgets[name] = (
                        folder,
                        FlightReadingWidget(self.server.gui, "Manager input"),
                        FlightReadingWidget(
                            self.server.gui, "Processed command", "slider"
                        ),
                        FlightReadingWidget(self.server.gui, "Clipped"),
                    )
            folder, raw, command, clipped = self._action_widgets[name]
            folder.visible = True
            with folder:
                raw.update(Reading(item["input"]))
                command.update(Reading(item["command"], bounds=item.get("bounds")))
                clipped.update(Reading(item["clipped"]))
        for name, (folder, *_widgets) in self._action_widgets.items():
            if name not in seen:
                folder.visible = False

    def clear_histories(self):
        self.last_frame = None
        if self._plotter is not None:
            self._plotter.clear_histories()
        if self._owns_trail:
            self._trail.clear()

    def refresh_trajectory(self, *, force=False):
        if self._spatial is not None:
            return self._spatial.refresh(force=force)
        return False

    def snapshot(self):
        return None if self.last_frame is None else asdict(self.last_frame)

    def close(self):
        if self._spatial is not None:
            self._spatial.close()
            self._spatial = None
            self._position_panel = None
        if self._plotter is not None:
            self._plotter.cleanup()
            self._plotter = None
        for widget in self._widgets.values():
            widget.remove()
        self._widgets.clear()
        for folder, *widgets in self._action_widgets.values():
            for widget in widgets:
                widget.remove()
            folder.remove()
        self._action_widgets.clear()
        if self._position_panel is not None:
            self._position_panel.remove()
            self._position_panel = None
