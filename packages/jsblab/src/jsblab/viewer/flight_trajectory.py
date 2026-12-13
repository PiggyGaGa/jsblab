# Copyright 2026, The jsblab Contributors
# SPDX-License-Identifier: Apache-2.0
"""VIS-011/012, TST-385–387: native Viser + Plotly spatial trajectory panels.

Reuse the existing bounded ENU FlightTrail and Viser's public add_plotly API.
No renderer, task path, physics step or private plotting API is implemented.
"""

import math
import time
from collections import deque

import numpy as np


def trajectory_figures(points, *, revision_2d="initial-2d", revision_3d="initial-3d"):
    """Preserve chronological sample order, including loops and revisited x values."""
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise ImportError(
            "Spatial plots require the viewer extra: uv sync --locked --package jsblab --extra viewer"
        ) from error
    coordinates = np.asarray(points, dtype=np.float64)
    if coordinates.ndim == 1 and coordinates.size == 0:
        coordinates = np.empty((0, 3))
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError(
            "Spatial trajectory requires finite ENU points with shape [N,3]"
        )
    east, north, up = (coordinates[:, index].tolist() for index in range(3))
    two = go.Figure()
    three = go.Figure()
    for tag, name, mode, color, size, selection in (
        ("trail", "Flight path", "lines", "#3b82f6", 4, slice(None)),
        ("oldest", "Oldest retained point", "markers", "#16a34a", 6, slice(0, 1)),
        ("current", "Current position", "markers", "#f97316", 8, slice(-1, None)),
    ):
        common = dict(
            name=name,
            mode=mode,
            line=dict(color=color, width=3),
            marker=dict(color=color, size=size),
        )
        two.add_trace(
            go.Scatter(
                x=east[selection],
                y=north[selection],
                uid=f"2d-{tag}",
                hovertemplate="East: %{x:.2f} m<br>North: %{y:.2f} m<extra>%{fullData.name}</extra>",
                **common,
            )
        )
        three.add_trace(
            go.Scatter3d(
                x=east[selection],
                y=north[selection],
                z=up[selection],
                uid=f"3d-{tag}",
                hovertemplate="East: %{x:.2f} m<br>North: %{y:.2f} m<br>Local up: %{z:.2f} m<extra>%{fullData.name}</extra>",
                **common,
            )
        )
    common_layout = dict(
        template="plotly_white",
        margin=dict(l=45, r=12, t=35, b=40),
        legend=dict(orientation="h", y=-0.18),
        font=dict(size=11),
    )
    two.update_layout(
        **common_layout,
        title="2D spatial trajectory (ENU)",
        xaxis=dict(
            title="East (m)", uirevision=revision_2d, autorange=True, zeroline=True
        ),
        yaxis=dict(
            title="North (m)",
            scaleanchor="x",
            scaleratio=1,
            uirevision=revision_2d,
            autorange=True,
        ),
        uirevision=revision_2d,
    )
    three.update_layout(
        **common_layout,
        title="3D spatial trajectory (ENU)",
        uirevision=revision_3d,
        scene=dict(
            xaxis=dict(title="East (m)"),
            yaxis=dict(title="North (m)"),
            zaxis=dict(title="Up from NED origin (m)"),
            aspectmode="data",
            uirevision=revision_3d,
        ),
    )
    return two, three


class SpatialTrajectoryPanels:
    def __init__(self, server, trail, *, refresh_hz=2.0):
        if not math.isfinite(refresh_hz) or refresh_hz <= 0:
            raise ValueError("trajectory_plot_hz must be positive and finite")
        self.server, self.trail = server, trail
        self.interval = 1.0 / refresh_hz
        self.panels = []
        self.plots = []
        self._commands = deque()
        self._fit = {"2d": 0, "3d": 0}
        self._last_revision = -1
        self._last_context = None
        self._last_update = -math.inf
        self._closed = False

    def setup(self):
        figures = trajectory_figures([])
        for index, (label, kind, figure) in enumerate(
            zip(
                ("2D spatial trajectory", "3D spatial trajectory"),
                ("2d", "3d"),
                figures,
                strict=True,
            )
        ):
            panel = self.server.gui.add_panel()
            self.panels.append(panel)
            if index == 0:
                panel.dock_left()
                panel.set_width(400)
            else:
                panel.dock_below(self.panels[0])
            with panel.add_tab(label):
                self.server.gui.add_markdown(
                    "Actual retained flight path. East/North/local-up are in metres; "
                    "local up is relative to the NED origin, not an AGL/MSL label. "
                    "Starts paused: Play or Step adds points to the path."
                )
                button = self.server.gui.add_button(f"Fit {kind.upper()} trajectory")

                @button.on_click
                def _(_event, chart=kind):
                    # Same main-thread action-queue principle as BaseViewer.
                    self._commands.append(chart)

                self.plots.append(
                    self.server.gui.add_plotly(
                        figure,
                        aspect=0.7,
                        config={
                            "displayModeBar": True,
                            "displaylogo": False,
                            "scrollZoom": True,
                        },
                    )
                )
        self._last_revision = self.trail.revision
        self._last_context = (self.trail.key, self.trail.generation)

    def refresh(self, *, force=False):
        if self._closed or not self.plots:
            return False
        while self._commands:
            self._fit[self._commands.popleft()] += 1
            force = True
        context = (self.trail.key, self.trail.generation)
        changed_context = context != self._last_context
        if not force and self.trail.revision == self._last_revision:
            return False
        now = time.monotonic()
        if (
            not force
            and not changed_context
            and now - self._last_update < self.interval
        ):
            return False
        # Explicit subplot revisions also work when Viser preserves root uirevision.
        revisions = {
            kind: f"{context!r}:{kind}:{self._fit[kind]}" for kind in self._fit
        }
        figures = trajectory_figures(
            list(self.trail.points),
            revision_2d=revisions["2d"],
            revision_3d=revisions["3d"],
        )
        for plot, figure in zip(self.plots, figures, strict=True):
            plot.figure = figure
        self._last_update = now
        self._last_revision = self.trail.revision
        self._last_context = context
        return True

    def close(self):
        if self._closed:
            return
        self._closed = True
        for plot in self.plots:
            plot.remove()
        for panel in reversed(self.panels):
            panel.remove()
        self.plots.clear()
        self.panels.clear()
        self._commands.clear()
