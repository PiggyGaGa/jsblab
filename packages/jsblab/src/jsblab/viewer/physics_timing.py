# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Bounded capture controls adapted from mjlab's Viser timing workflow (VIS-029)."""

import time
from html import escape

from jsbsim_torch import PhysicsProfiler


def breakdown_html(report):
    """Render exclusive phase costs in descending order in a narrow Viser panel."""
    count = report["measured_steps"]
    total = report["requested_steps"]
    if report["complete"]:
        status = "Complete"
    elif report["stopped"]:
        status = "Stopped"
    elif report["warmed_steps"] < report["warmup_steps"]:
        status = f"Warmup {report['warmed_steps']}/{report['warmup_steps']}"
    else:
        status = "Recording"
    heading = f"<b>{status}</b> · {count}/{total} steps"
    if not count:
        if report["stopped"]:
            return heading + "<br>No complete samples."
        return heading + "<br>Press Play or Step to advance."
    clock = "CUDA stream" if report["clock"] == "cuda_stream" else "Host"
    rows = [
        heading,
        f"<div>{report['num_envs']} envs · {report['decimation']} substeps per step</div>",
        f"<div>{clock} · mean {report['mean_ms']:.2f} ms · p95 {report['p95_ms']:.2f} ms</div>",
        '<div style="margin:6px 0;opacity:.75">Self time per batch step · calls · ms · share</div>',
    ]
    for index, item in enumerate(report["phases"]):
        percent = item["percent"]
        color = "#e69033" if index == 0 else "#4285df"
        rows.append(
            '<div style="display:grid;grid-template-columns:minmax(0,1fr) auto auto auto;gap:7px;align-items:baseline">'
            f'<span style="overflow-wrap:anywhere">{escape(item["name"])}</span>'
            f'<span style="opacity:.7">{item["calls_per_step"]:g}×</span>'
            f"<b>{item['self_ms_per_step']:.2f}</b><span>{percent:.1f}%</span></div>"
            '<div style="height:3px;margin:2px 0 6px;background:#80808024">'
            f'<div style="height:100%;width:{percent:.3f}%;background:{color}"></div></div>'
        )
    return (
        '<div style="font-size:12px;font-variant-numeric:tabular-nums">'
        + "".join(rows)
        + "</div>"
    )


class PhysicsTimingPanel:
    """All state changes are applied on the viewer thread between control steps."""

    def __init__(self, gui, viewer):
        self.sim = viewer.env.unwrapped.sim
        self._original = self.sim.profiler
        self._final = None
        self._last = None
        self._next_refresh = 0.0
        with gui.add_folder("Physics Breakdown", expand_by_default=False):
            self.button = gui.add_button("Record 60 steps")
            self.display = gui.add_html(
                "Skip 5 warmup steps, then time 60 steps. Play to advance."
            )

            @self.button.on_click
            def _(_event):
                viewer.request_action("CUSTOM", ("physics_profile", None))

        self.update()

    def toggle(self):
        current = self.sim.profiler
        if current is not None and current.active:
            current.stop()
        else:
            self.sim.profiler = PhysicsProfiler()
        self._next_refresh = 0.0
        self.update()

    def update(self):
        profile = self.sim.profiler
        if profile is None:
            return
        key = (profile, profile.warmed, profile.measured_steps, profile.active)
        if key == self._last:
            return
        now = time.monotonic()
        if profile.active and now < self._next_refresh:
            return
        self._next_refresh = now + 0.25
        self._last = key
        self.button.label = "Stop recording" if profile.active else "Record 60 steps"
        self.display.content = breakdown_html(profile.summary())

    def report(self):
        if self._final is not None:
            return self._final
        profile = self.sim.profiler
        return {"physics_breakdown": profile.summary()} if profile is not None else {}

    def close(self):
        profile = self.sim.profiler
        if profile is not None and profile is not self._original and profile.active:
            profile.stop()
        self._final = self.report()
        self.sim.profiler = self._original
