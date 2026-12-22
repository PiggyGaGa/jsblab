# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Viser flight adaptation of mjlab's viewer/viser/viewer.py.

Reuse BaseViewer's complete scheduling/action lifecycle and extracted Viser
playback widgets. Replace only MuJoCo scene/readback and unsupported overlays.
VIS-001–004/018–021, SCP-023, TST-372–374/409–413. See requirements/27-flight-viewer.md.
"""

import math
import time
from collections import Counter
from dataclasses import asdict

import numpy as np

from jsblab.analysis.viser import LiveAnalysis
from jsblab.viewer.base import BaseViewer, ViewerAction
from jsblab.viewer.flight_scene import FlightViserScene
from jsblab.viewer.flight_telemetry import read_flight_telemetry
from jsblab.viewer.physics_timing import PhysicsTimingPanel
from jsblab.viewer.viewer_config import ViewerConfig
from jsblab.viewer.viser_controls import create_playback_controls


class FlightViserViewer(BaseViewer):
    def __init__(self, env, policy, frame_rate=30.0, verbosity=0, viser_server=None):
        super().__init__(env, policy, frame_rate, verbosity)
        if not 0 <= self.cfg.env_idx < env.num_envs:
            raise ValueError("viewer.env_idx is outside the environment batch")
        if not math.isfinite(self.cfg.aircraft_scale) or self.cfg.aircraft_scale <= 0:
            raise ValueError("aircraft_scale must be positive and finite")
        if not math.isfinite(self.cfg.distance) or self.cfg.distance <= 0:
            raise ValueError("viewer.distance must be positive and finite")
        if (
            not math.isfinite(self.cfg.attitude_distance)
            or self.cfg.attitude_distance <= 0
        ):
            raise ValueError("viewer.attitude_distance must be positive and finite")
        if self.cfg.flight_scene_mode not in ("Attitude", "Trajectory"):
            raise ValueError("flight_scene_mode must be Attitude or Trajectory")
        self._server = viser_server
        self._external_server = viser_server is not None
        self._scene = None
        self._analysis = None
        self._physics_panel = None
        self._closed = False
        self._env_idx = self.cfg.env_idx
        self._camera_env_idx = self._env_idx
        self._follow = self.cfg.origin_type != ViewerConfig.OriginType.WORLD
        self._fixed_target = np.asarray(self.cfg.lookat, dtype=float)
        self._camera_targets = {}
        self._camera_saved = {}
        self._display_mode = self.cfg.flight_scene_mode
        self._follow_control = None
        self._view_by_mode = {"Attitude": "Orbit", "Trajectory": "Orbit"}
        self._total_steps = 0
        self._host_seconds = Counter()
        self._camera_view = "Orbit"
        # Wait for the user to open the browser before advancing the aircraft.
        self.pause()

    def setup(self):
        try:
            import viser
        except ImportError as error:
            raise ImportError(
                "Install the optional viewer: uv sync --locked --package jsblab --extra viewer"
            ) from error
        if self._server is None:
            self._server = viser.ViserServer(label="jsblab")
        entity = next(iter(self.env.unwrapped.scene.entities.values()), None)
        visual = entity.cfg.get_visual_model() if entity is not None else None
        self._scene = FlightViserScene(
            self._server, self.cfg, visual=visual, num_envs=self.env.num_envs
        )
        self._analysis = LiveAnalysis(
            self._server.gui,
            self.cfg.flight_history_length,
            self.cfg.signal_comparisons,
        )
        self.env.unwrapped.last_physics_seconds = 0.0
        tabs = self._server.gui.add_tab_group()
        self._server.gui.main_panel.dock_right()
        self._server.gui.main_panel.set_width(340)
        with tabs.add_tab("Playback", icon=viser.Icon.SETTINGS):
            self._status = self._server.gui.add_markdown("")
            with self._server.gui.add_folder("Timing", expand_by_default=False):
                self._timing = self._server.gui.add_markdown("")
                self._physics_panel = PhysicsTimingPanel(self._server.gui, self)
            self._pause_button, self._step_button = create_playback_controls(
                self._server, self
            )
            with self._server.gui.add_folder("Scene"):
                mode = self._server.gui.add_dropdown(
                    "Display",
                    options=["Attitude", "Trajectory"],
                    initial_value=self._display_mode,
                )

                @mode.on_update
                def _(_event):
                    self.request_action("CUSTOM", ("mode", mode.value))

                selector = self._server.gui.add_dropdown(
                    "Environment",
                    options=[str(i) for i in range(self.env.num_envs)],
                    initial_value=str(self._env_idx),
                )

                @selector.on_update
                def _(_event):
                    self.request_action("CUSTOM", ("env", int(selector.value)))

                if self._scene.capacity > 1:
                    selected = self._server.gui.add_checkbox(
                        "Show only selected", initial_value=False
                    )

                    @selected.on_update
                    def _(_event):
                        self.request_action("CUSTOM", ("selected", selected.value))

                self._follow_control = self._server.gui.add_checkbox(
                    "Trajectory follow",
                    initial_value=self._follow,
                    visible=self._display_mode == "Trajectory",
                )

                @self._follow_control.on_update
                def _(_event):
                    self.request_action(
                        "CUSTOM", ("follow", self._follow_control.value)
                    )

                clear = self._server.gui.add_button("Clear trajectory")

                @clear.on_click
                def _(_event):
                    self.request_action("CUSTOM", ("clear", None))

                camera = self._server.gui.add_button("Reset camera")

                @camera.on_click
                def _(_event):
                    self.request_action("CUSTOM", ("camera", None))

                views = self._server.gui.add_button_group(
                    "View", options=["Orbit", "Top", "Side"]
                )

                @views.on_click
                def _(event):
                    self.request_action("CUSTOM", ("view", event.target.value))

        self.sync_env_to_viewer()

    def _handle_custom_action(self, action, payload):
        if action != ViewerAction.CUSTOM or not isinstance(payload, tuple):
            return False
        kind, value = payload
        if kind == "physics_profile" and self._physics_panel is not None:
            self._physics_panel.toggle()
        elif kind == "env":
            if not 0 <= value < self.env.num_envs:
                raise ValueError("Selected environment is outside the batch")
            self._env_idx = value
            self._scene.clear()
        elif kind == "selected":
            self._scene.set_show_only_selected(bool(value))
            self._camera_saved.clear()
            self._camera_targets.clear()
        elif kind == "mode" and value in ("Attitude", "Trajectory"):
            if value != self._display_mode:
                self._save_cameras()
                self._display_mode = value
                self._camera_view = self._view_by_mode[value]
                if self._scene is not None:
                    self._scene.set_mode(value)
                self._camera_targets.clear()
                if self._follow_control is not None:
                    self._follow_control.visible = value == "Trajectory"
        elif kind == "follow":
            self._follow = bool(value)
            if self._display_mode == "Trajectory" and self._follow:
                self._forget_camera()
            if not self._follow and self._scene is not None:
                # Freeze the current view; do not jump to the navigation origin.
                self._fixed_target = self._scene.position.copy()
        elif kind == "clear":
            self._scene.clear()
        elif kind == "camera":
            self._forget_camera()
        elif kind == "view" and value in ("Orbit", "Top", "Side"):
            self._camera_view = value
            self._view_by_mode[self._display_mode] = value
            self._forget_camera()
        else:
            return False
        return True

    def _execute_step(self):
        start = time.perf_counter()
        succeeded = super()._execute_step()
        if succeeded:
            self._total_steps += 1
            now = time.perf_counter()
            if self._analysis is not None:
                physics = self.env.unwrapped.last_physics_seconds
                self._host_seconds["Policy + obs"] += self._last_policy_seconds
                self._host_seconds["Physics"] += physics
                self._host_seconds["Env overhead"] += (
                    now - start - physics - self._last_policy_seconds
                )
            # Check transition diagnostics, including faults in unselected rows.
            extras = self.env.unwrapped.extras
            if bool((extras["fault_codes"] != 0).any()) or bool(
                extras["termination_terms"]["observation_fault"].any()
            ):
                self._last_error = "Flight transition reported simulation or observation faults; reset to recover."
                self.pause()
                return False
            if self._scene is not None:
                self._scene.sample(self.env.unwrapped, self._env_idx)
            if self._analysis is not None:
                sampled = time.perf_counter()
                self._host_seconds["Checks + scene"] += sampled - now
                self._analysis.update(
                    self.env.unwrapped, self._env_idx, self.get_status().paused
                )
                self._host_seconds["Analysis"] += time.perf_counter() - sampled
        return succeeded

    def _timing_ms(self):
        if not self._total_steps:
            return {}
        return {
            name: round(seconds * 1000 / self._total_steps, 3)
            for name, seconds in self._host_seconds.items()
        }

    def reset_environment(self):
        super().reset_environment()
        if self._scene is not None:
            self._scene.clear()
        if self._analysis is not None:
            self._analysis.reset()
        self._camera_targets.clear()
        self._camera_saved.clear()

    def sync_viewer_to_env(self):
        # GUI callbacks enqueue playback actions; pose remains physics-owned.
        pass

    def sync_env_to_viewer(self):
        import viser

        start = time.perf_counter()
        self._scene.sample(self.env.unwrapped, self._env_idx)
        self._scene.update_trail()
        self._sync_cameras()
        status = self.get_status()
        if self._analysis is not None:
            self._analysis.update(self.env.unwrapped, self._env_idx, status.paused)
        self._pause_button.label = "Play" if status.paused else "Pause"
        self._pause_button.icon = (
            viser.Icon.PLAYER_PLAY if status.paused else viser.Icon.PLAYER_PAUSE
        )
        self._step_button.disabled = not status.paused
        self._status.content = (
            f"**{'Paused' if status.paused else 'Running'}** · Env {self._env_idx}  \n"
            f"Steps: {status.step_count} · Speed: {status.speed_label}"
            + (f"  \n**Error:** {status.last_error}" if status.last_error else "")
        )
        timing = (
            f"Actual RT: {status.actual_realtime:.2f}x · Server FPS: {status.smoothed_fps:.0f}"
            + (" · CAPPED" if status.capped else "")
        )
        if self._physics_panel is not None:
            sim = self.env.unwrapped.sim
            compilation = sim.physics_compilation
            execution = sim.physics_execution
            if compilation is not None:
                mode = (
                    "CUDA Graph" if compilation.get("cuda_graph") else "TorchInductor"
                )
                timing += (
                    f"  \n{mode} · {len(compilation['regions'])} regions"
                    f" · warmup {compilation['warmup_seconds']:.1f} s"
                )
            else:
                timing += "  \nEager"
            if execution is not None and execution["fallbacks"]:
                timing += (
                    f"  \nAuto fallback · {len(execution['fallbacks'])} failed attempts"
                )
        if self._total_steps:
            budget = 1000 * self.env.unwrapped.step_dt / status.speed_multiplier
            timing += f"  \nHost mean per step · budget {budget:.1f} ms"
            for name, ms in self._timing_ms().items():
                timing += f"  \n{name}: {ms:.2f} ms"
        self._timing.content = timing
        if self._physics_panel is not None:
            self._physics_panel.update()
        if not status.paused:
            self._host_seconds["Viewer sync"] += time.perf_counter() - start

    def _sync_cameras(self):
        azimuth, elevation = (
            math.radians(self.cfg.azimuth),
            math.radians(self.cfg.elevation),
        )
        if self._camera_view == "Top":
            elevation = math.radians(-89.9)
        elif self._camera_view == "Side":
            elevation = 0.0
        attitude = self._display_mode == "Attitude"
        distance = self.cfg.attitude_distance if attitude else self.cfg.distance
        center = np.zeros(3)
        if attitude and self.env.num_envs > 1:
            center = self._scene.attitude_center
            distance += 2.0 * np.linalg.norm(center)
            if center[1] > 0 and self._camera_view == "Orbit":
                # A shallow orbit hides the back row behind the front labels.
                elevation = min(elevation, math.radians(-45))
        offset = distance * np.array(
            (
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                -math.sin(elevation),
            )
        )
        target = (
            center
            if attitude
            else (self._scene.position if self._follow else self._fixed_target)
        )
        for client_id, client in self._server.get_clients().items():
            previous = self._camera_targets.get(client_id)
            if previous is None:
                saved = self._camera_saved.get((client_id, self._display_mode))
                client.camera.position = target + (
                    offset if saved is None else saved[0]
                )
                client.camera.look_at = target + (
                    np.zeros(3) if saved is None else saved[1]
                )
            elif (
                self._follow and not attitude and self._camera_env_idx == self._env_idx
            ):
                # Translate the user-orbited camera instead of resetting its orbit.
                delta = target - previous
                client.camera.position = np.asarray(client.camera.position) + delta
                client.camera.look_at = np.asarray(client.camera.look_at) + delta
            self._camera_targets[client_id] = target.copy()
        # A selection change starts a new follow baseline without moving the camera.
        self._camera_env_idx = self._env_idx

    def _save_cameras(self):
        if self._server is None:
            return
        for client_id, client in self._server.get_clients().items():
            target = self._camera_targets.get(client_id)
            if target is not None:
                self._camera_saved[(client_id, self._display_mode)] = (
                    np.array(client.camera.position, copy=True) - target,
                    np.array(client.camera.look_at, copy=True) - target,
                )

    def _forget_camera(self):
        self._camera_saved = {
            key: value
            for key, value in self._camera_saved.items()
            if key[1] != self._display_mode
        }
        self._camera_targets.clear()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._physics_panel is not None:
                self._physics_panel.close()
            if self._analysis is not None:
                self.env.unwrapped.last_physics_seconds = None
                self._analysis.close()
                self._analysis = None
        finally:
            if self._server is not None and not self._external_server:
                self._server.stop()

    def is_running(self):
        return not self._closed

    def session_summary(self):
        """Interactive resets change rollout conditions; do not label as evaluation."""
        # Preserve the session schema without reading instrument data every frame.
        flight = None
        if self._server is not None and self._scene is not None:
            flight = asdict(read_flight_telemetry(self.env.unwrapped, self._env_idx))
        return {
            "format": "jsblab-viewer/v1",
            "viewer": "viser",
            "steps": self._total_steps,
            "steps_since_reset": self._step_count,
            "host_ms_per_step": self._timing_ms(),
            **(self._physics_panel.report() if self._physics_panel is not None else {}),
            "env_idx": self._env_idx,
            "scene_mode": self._display_mode,
            "last_error": self._last_error,
            "flight": flight,
        }
