# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Native flight scene adaptation of mjlab/viewer/viser/scene.py.

VIS-002/003, TST-372: replace mjviser/MuJoCo geometry and readback with
Viser primitives and an owned, selected native state. Physics is read-only.
"""

from collections import deque

import numpy as np
import torch
from jsbsim_torch.math.rotation import from_euler, multiply, normalize_quaternion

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
    """Render the selected aircraft mesh or fallback glyph in its FRD frame."""

    def __init__(self, server, cfg, *, visual: VisualMesh | None = None):
        self.server = server
        self.cfg = cfg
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
        if visual is None:
            self._add_glyph()
        else:
            self._mesh = server.scene.add_glb(
                "/aircraft/mesh",
                load_visual_glb(visual),
                scale=visual.scale * cfg.aircraft_scale,
                wxyz=tuple(
                    from_euler(
                        torch.tensor(visual.rpy_rad, dtype=torch.float64)
                    ).tolist()
                ),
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

    def _add_glyph(self):
        scale = self.cfg.aircraft_scale
        for name, dimensions, position, color in (
            ("fuselage", (8.0, 0.8, 0.8), (0.0, 0.0, 0.0), (220, 220, 230)),
            ("nose", (1.0, 0.65, 0.65), (4.0, 0.0, 0.0), (235, 90, 50)),
            ("wing", (1.2, 10.0, 0.15), (0.5, 0.0, 0.0), (70, 140, 230)),
            ("tail", (0.8, 3.5, 0.12), (-3.2, 0.0, 0.0), (70, 140, 230)),
            ("fin", (1.0, 0.12, 1.5), (-3.2, 0.0, -0.75), (70, 140, 230)),
        ):
            self.server.scene.add_box(
                f"/aircraft/{name}",
                dimensions=tuple(scale * v for v in dimensions),
                position=tuple(scale * v for v in position),
                color=color,
            )

    @property
    def display_position(self):
        return self.position if self.mode == "Trajectory" else np.zeros(3)

    def set_mode(self, mode):
        if mode not in ("Attitude", "Trajectory"):
            raise ValueError("Scene mode must be Attitude or Trajectory")
        self.mode = mode
        trajectory = mode == "Trajectory"
        with self.server.atomic():
            self._aircraft.position = self.display_position
            self._grid.visible = trajectory
            self._world_axes.visible = trajectory
            self._attitude_axes.visible = not trajectory
            if self._trail_handle is not None:
                self._trail_handle.visible = trajectory and len(self.trail.points) > 1
        self._trail_dirty = True

    def sample(self, env, env_idx):
        episode = int(env.runtime.episodes[env_idx])
        sample_key = (env_idx, episode, env.common_step_counter)
        if sample_key == self._sample_key:
            return
        state = env.sim.read_state([env_idx])
        position, orientation = ned_to_enu(state.position_ned[0], state.quaternion[0])
        pose = torch.cat((position, orientation)).detach().cpu().numpy()
        if not np.isfinite(pose).all():
            raise ValueError("Cannot display a nonfinite flight pose")
        self.position = pose[:3].copy()
        self.orientation = pose[3:].copy()
        mesh_position = None
        if self._visual is not None:
            cg = env.sim.read_mass_sample().cg_body[env_idx]
            offset = cg.new_tensor(self._visual.origin_frd_m) - cg
            mesh_position = (offset * self.cfg.aircraft_scale).detach().cpu().numpy()
            if not np.isfinite(mesh_position).all():
                raise ValueError("Cannot display a nonfinite aircraft mesh offset")
        with self.server.atomic():
            self._aircraft.position = self.display_position
            self._aircraft.wxyz = self.orientation
            if self._mesh is not None:
                self._mesh.position = mesh_position
        self.trail.append(
            self.position, key=(env_idx, episode), step=env.common_step_counter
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
