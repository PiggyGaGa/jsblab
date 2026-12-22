# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Native flight scene adaptation of mjlab/viewer/viser/scene.py.

VIS-002/003/016/017: keep mjlab's batched transforms and selected-only option.
Replace mjviser/MuJoCo readback with owned native flight states.
"""

from collections import deque

import numpy as np
import torch
from jsbsim_torch.math.rotation import (
    from_euler,
    multiply,
    normalize_quaternion,
    rotate,
)

from jsblab.asset_zoo import VisualMesh
from jsblab.viewer.visual_mesh import load_visual_glb


def ned_to_enu(position, quaternion):
    """FRD aircraft -> ENU display, retaining FRD mesh-local axes and wxyz.

    ENU = (east, north, up) = (NED.y, NED.x, -NED.z). The proper
    rotation has quaternion (0, sqrt(1/2), sqrt(1/2), 0). Compose it on
    the LEFT of body->NED; do not reinterpret Euler angles or mirror axes.
    """
    enu = torch.stack((position[..., 1], position[..., 0], -position[..., 2]), -1)
    basis = quaternion.new_tensor((0.0, 2**-0.5, 2**-0.5, 0.0))
    # multiply's cross product requires equal ranks, including batched poses.
    return enu, multiply(basis.expand_as(quaternion), normalize_quaternion(quaternion))


class FlightTrail:
    """Bounded selected-row trajectory; never join different episodes/rows."""

    def __init__(self, max_points):
        if type(max_points) is not int or max_points < 2:
            raise ValueError("trail_max_points must be an integer >= 2")
        self.points = deque(maxlen=max_points)
        self.key = None
        self.step = None
        self.revision = 0
        self.generation = 0

    def clear(self):
        self.points.clear()
        self.key = self.step = None
        self.revision += 1
        self.generation += 1

    def append(self, position, *, key, step):
        if key != self.key:
            self.clear()
            self.key = key
        if step != self.step:
            self.points.append(np.array(position, dtype=np.float32, copy=True))
            self.step = step
            self.revision += 1

    def segments(self):
        points = np.asarray(self.points, dtype=np.float32).reshape(-1, 3)
        return np.stack((points[:-1], points[1:]), axis=1)


class FlightViserScene:
    """One selected aircraft and a bounded set of independent neighbors."""

    def __init__(self, server, cfg, *, visual: VisualMesh | None = None, num_envs=1):
        self.server = server
        self.cfg = cfg
        if type(cfg.max_extra_envs) is not int or cfg.max_extra_envs < 0:
            raise ValueError("max_extra_envs must be a non-negative integer")
        if not np.isfinite(cfg.attitude_spacing) or cfg.attitude_spacing <= 0:
            raise ValueError("attitude_spacing must be positive and finite")
        self.num_envs = num_envs
        self.capacity = min(num_envs, 1 + cfg.max_extra_envs)
        self.show_only_selected = False
        self._poses = None
        # As in mjlab's Viser scene, selection is independent of instance order.
        self._ids = list(range(self.capacity))
        self._selected_slot = 0
        slots = np.arange(self.capacity)
        columns = (
            self.capacity
            if self.capacity <= 3
            else int(np.ceil(np.sqrt(self.capacity)))
        )
        self._slots = np.column_stack((slots % columns, slots // columns, slots * 0))
        self._slots = self._slots * (cfg.attitude_spacing * cfg.aircraft_scale)
        self._labels = [
            server.scene.add_label(
                f"/env-labels/{i}",
                "",
                anchor="bottom-center",
                visible=False,
            )
            for i in range(self.capacity)
            if self.capacity > 1
        ]
        self.trail = FlightTrail(cfg.trail_max_points)
        self.position = np.zeros(3)
        self.orientation = np.array([1.0, 0.0, 0.0, 0.0])
        self.mode = cfg.flight_scene_mode
        if self.mode not in ("Attitude", "Trajectory"):
            raise ValueError("flight_scene_mode must be Attitude or Trajectory")
        self._trail_handle = None
        self._sample_key = None
        self._trail_dirty = True
        self._aircraft = server.scene.add_frame(
            "/aircraft", show_axes=False, axes_length=4.0, axes_radius=0.05
        )
        self._visual = visual
        self._mesh = None
        self._glyphs = []
        if visual is None:
            self._glyphs.append(self._aircraft)
            self._add_glyph("/aircraft")
            for i in range(1, self.capacity):
                name = f"/neighbors/{i}"
                self._glyphs.append(server.scene.add_frame(name, show_axes=False))
                self._add_glyph(name)
        else:
            glb = load_visual_glb(visual)
            self._rotation = from_euler(
                torch.tensor(visual.rpy_rad, dtype=torch.float64)
            )
            scale = visual.scale * cfg.aircraft_scale
            if self.capacity == 1:
                self._mesh = server.scene.add_glb(
                    "/aircraft/mesh",
                    glb,
                    scale=scale,
                    wxyz=tuple(self._rotation.tolist()),
                )
            else:
                # A single shared GLB. Per-instance scale leaves world positions in metres.
                self._mesh = server.scene.add_batched_glb(
                    "/aircraft-instances",
                    glb,
                    batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (self.capacity, 1)),
                    batched_positions=self._slots,
                    batched_scales=np.full(self.capacity, scale, dtype=np.float32),
                    lod="off",
                )
        server.scene.set_up_direction("+z")
        # Local navigation reference plane, not reconstructed terrain/MSL ground.
        self._grid = server.scene.add_grid(
            "/navigation-grid",
            width=10000.0,
            height=10000.0,
            cell_size=100.0,
            section_size=1000.0,
            plane="xy",
        )
        self._world_axes = server.scene.add_frame(
            "/enu", axes_length=20.0, axes_radius=0.1
        )
        self._attitude_axes = server.scene.add_frame(
            "/attitude-reference", axes_length=7.0, axes_radius=0.05
        )
        self.set_mode(self.mode)

    def _add_glyph(self, path):
        scale = self.cfg.aircraft_scale
        for name, dimensions, position, color in (
            ("fuselage", (8.0, 0.8, 0.8), (0.0, 0.0, 0.0), (220, 220, 230)),
            ("nose", (1.0, 0.65, 0.65), (4.0, 0.0, 0.0), (235, 90, 50)),
            ("wing", (1.2, 10.0, 0.15), (0.5, 0.0, 0.0), (70, 140, 230)),
            ("tail", (0.8, 3.5, 0.12), (-3.2, 0.0, 0.0), (70, 140, 230)),
            ("fin", (1.0, 0.12, 1.5), (-3.2, 0.0, -0.75), (70, 140, 230)),
        ):
            self.server.scene.add_box(
                f"{path}/{name}",
                dimensions=tuple(scale * v for v in dimensions),
                position=tuple(scale * v for v in position),
                color=color,
            )

    @property
    def display_position(self):
        return (
            self.position
            if self.mode == "Trajectory"
            else self._slots[self._selected_slot]
        )

    @property
    def attitude_center(self):
        return np.zeros(3) if self.show_only_selected else self._slots.max(axis=0) / 2

    def set_show_only_selected(self, enabled):
        self.show_only_selected = enabled
        self._sample_key = None

    def _draw(self):
        if self._poses is None:
            return
        poses = self._poses
        count = len(poses)
        attitude = self.mode == "Attitude"
        positions = self._slots[:count] if attitude else poses[:, :3]
        for i, label in enumerate(self._labels):
            selected = i == self._selected_slot
            label.visible = count > 1 and (attitude or selected)
            if label.visible:
                label.position = positions[i] + [0, 0, 5 * self.cfg.aircraft_scale]
                label.text = f"Env {self._ids[i]}" + (" (selected)" if selected else "")
                label.font_screen_scale = 1.3 if selected else 1.0
        if self._mesh is None:
            for i, frame in enumerate(self._glyphs):
                frame.visible = i < count
                if i < count:
                    frame.position = positions[i]
                    frame.wxyz = poses[i, 3:7]
            return
        self._aircraft.position = self.display_position
        self._aircraft.wxyz = self.orientation
        if self.capacity == 1:
            self._mesh.position = poses[0, 7:10]
        else:
            # The batched mesh has no per-instance parent frame. Compose the
            # local visual transform with each body's world transform explicitly.
            self._mesh.batched_positions = (positions + poses[:, 7:10]).astype(
                np.float32
            )
            self._mesh.batched_wxyzs = poses[:, 10:14].astype(np.float32)
            self._mesh.batched_scales = np.full(
                count, self._visual.scale * self.cfg.aircraft_scale, dtype=np.float32
            )

    def set_mode(self, mode):
        if mode not in ("Attitude", "Trajectory"):
            raise ValueError("Scene mode must be Attitude or Trajectory")
        self.mode = mode
        trajectory = mode == "Trajectory"
        with self.server.atomic():
            self._draw()
            self._grid.visible = trajectory
            self._world_axes.visible = trajectory
            self._attitude_axes.visible = not trajectory
            if self._trail_handle is not None:
                self._trail_handle.visible = trajectory and len(self.trail.points) > 1
        self._trail_dirty = True

    def sample(self, env, env_idx):
        # Each ID owns a fixed slot. Selecting a hidden ID replaces just its
        # slot occupant, leaving the other aircraft in place (VIS-017).
        slot = env_idx % self.capacity
        self._ids[slot] = env_idx
        ids = [env_idx] if self.show_only_selected else self._ids.copy()
        selected = 0 if self.show_only_selected else slot
        episodes = env.runtime.episodes[ids].tolist()
        sample_key = (env_idx, tuple(episodes), env.common_step_counter)
        if sample_key == self._sample_key:
            return
        state = env.sim.read_state(ids)
        position, orientation = ned_to_enu(state.position_ned, state.quaternion)
        fields = [position, orientation]
        if self._visual is not None:
            cg = env.sim.read_mass_sample().cg_body[ids]
            offset = (
                cg.new_tensor(self._visual.origin_frd_m) - cg
            ) * self.cfg.aircraft_scale
            if self.capacity == 1:
                fields.append(offset)
            else:
                local = self._rotation.to(orientation).expand_as(orientation)
                fields.extend(
                    (rotate(orientation, offset), multiply(orientation, local))
                )
        poses = torch.cat(fields, dim=1).detach().cpu().numpy()
        if not np.isfinite(poses).all():
            raise ValueError("Cannot display a nonfinite flight pose or mesh offset")
        self._poses = poses
        self._selected_slot = selected
        self.position = poses[selected, :3].copy()
        self.orientation = poses[selected, 3:7].copy()
        with self.server.atomic():
            self._draw()
        self.trail.append(
            self.position,
            key=(env_idx, episodes[selected]),
            step=env.common_step_counter,
        )
        self._sample_key = sample_key
        self._trail_dirty = True

    def update_trail(self):
        if self.mode != "Trajectory":
            return
        if not self._trail_dirty:
            return
        # Viser replaces nodes with the same name. Keep one bounded line object.
        segments = self.trail.segments()
        if len(segments):
            self._trail_handle = self.server.scene.add_line_segments(
                "/trajectory", points=segments, colors=(255, 180, 40), line_width=3.0
            )
        elif self._trail_handle is not None:
            self._trail_handle.remove()
            self._trail_handle = None
        self._trail_dirty = False

    def clear(self):
        self.trail.clear()
        if self._trail_handle is not None:
            self._trail_handle.remove()
            self._trail_handle = None
        self._sample_key = None
        self._trail_dirty = True
        self.update_trail()
