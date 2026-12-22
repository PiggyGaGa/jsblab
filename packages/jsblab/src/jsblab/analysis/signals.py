# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Live adapter of mjlab viewer/viser/{overlays,term_plotter}.py (VIS-019).

Keep selected-row manager readback and bounded histories. A shared sample
clock lets the browser overlay signals and switch charts without resampling.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from threading import Lock

import torch

from jsblab.viewer.flight_telemetry import number, read_flight_telemetry

Signal = tuple[str, str, str]  # Group, name, unit.


def _observations(env, index):
    """Read the committed buffer. Never compute or resample observation terms."""
    for group, values in env.obs_buf.items():
        if isinstance(values, Mapping):
            for name, batch in values.items():
                yield f"{group}/{name}", batch[index]
            continue
        row = values[index]
        names = env.observation_manager.active_terms[group]
        shapes = env.observation_manager.group_obs_term_dim[group]
        if len(names) == 1:
            yield f"{group}/{names[0]}", row
        elif (
            row.ndim == 1
            and len(names) == len(shapes)
            and all(len(shape) == 1 for shape in shapes)
            and sum(shape[0] for shape in shapes) == row.numel()
        ):
            pieces = row.split([shape[0] for shape in shapes])
            for name, piece in zip(names, pieces, strict=True):
                yield f"{group}/{name}", piece
        else:
            yield group, row


def _task_vector(signal_names, group, name, row):
    # Scalar/vector channels only. Images and large feature maps stay on device.
    if row.numel() > 128:
        return
    values = row.detach().reshape(-1).cpu().tolist()
    labels = signal_names.get(f"{group}/{name}", ())
    for i, value in enumerate(values):
        if len(labels) == len(values):
            label, unit = labels[i]
        else:
            label = name if len(values) == 1 else f"{name} [{i + 1}]"
            unit = ""
        yield (group, label, unit), number(value)


@torch.no_grad()
def sample_signals(env, index):
    """Return immutable scalar values for the current state and completed step."""
    frame = read_flight_telemetry(env, index)
    samples = {}
    for group, readings in frame.groups.items():
        if group == "Identity":
            continue
        for name, reading in readings.items():
            if isinstance(reading.value, (list, tuple)):
                labels = name.split(" / ")
                if len(labels) != len(reading.value):
                    labels = [f"{name} [{i + 1}]" for i in range(len(reading.value))]
                elif len(labels) > 1:
                    prefix = labels[0].rsplit(" ", 1)
                    if len(prefix) == 2:
                        labels[1:] = [f"{prefix[0]} {part}" for part in labels[1:]]
                for label, value in zip(labels, reading.value, strict=True):
                    samples[group, label, reading.unit] = number(value)
            elif isinstance(reading.value, (int, float)):
                samples[group, name, reading.unit] = number(reading.value)

    labels = env.cfg.viewer.signal_names
    for name, row in _observations(env, index):
        samples.update(_task_vector(labels, "Observations", name, row))
    for name in env.command_manager.active_terms:
        command = env.command_manager.get_command(name)
        if command is not None:
            samples.update(_task_vector(labels, "Targets", name, command[index]))

    # An automatic reset already exposes the next initial state. Never attach
    # the previous transition's reward, actions or metrics to that state.
    if int(env.episode_length_buf[index]) > 0:
        for action in frame.actions:
            for field, group in (
                ("input", "Actions"),
                ("command", "Processed actions"),
                ("clipped", "Clipping"),
            ):
                if action[field] is not None:
                    samples[group, action["name"], ""] = number(action[field])
        samples["Reward", "Total reward", ""] = number(env.reward_buf[index])
        for group, manager in (
            ("Reward rates", env.reward_manager),
            ("Metrics", env.metrics_manager),
        ):
            for name, values in manager.get_active_iterable_terms(index):
                for i, value in enumerate(values):
                    label = name if len(values) == 1 else f"{name} [{i + 1}]"
                    samples[group, label, ""] = number(value)
    return frame.key, samples


def _resolve_comparisons(config, columns):
    """Reference existing channels only. Never infer physical meaning from names."""
    channels = list(columns)
    lookup = {}
    for i, (group, name, _) in enumerate(channels):
        path = f"{group}/{name}"
        lookup[path] = None if path in lookup else i
    result = []
    for title, paths in config.items():
        if len(paths) not in (2, 3):
            continue
        target, feedback = (lookup.get(path) for path in paths[:2])
        if target is None or feedback is None or target == feedback:
            continue
        unit = channels[target][2]
        if channels[feedback][2] != unit:
            continue
        error = lookup.get(paths[2]) if len(paths) == 3 else None
        if error in (target, feedback) or (
            error is not None and channels[error][2] != unit
        ):
            error = None
        result.append(
            {"title": title, "target": target, "feedback": feedback, "error": error}
        )
    return result


class SignalHistory:
    """Single simulation writer, independent read-only browser cursors."""

    def __init__(self, capacity, comparisons=None):
        if type(capacity) is not int or capacity < 2:
            raise ValueError("flight_history_length must be an integer >= 2")
        self._lock = Lock()
        self._rows = deque(maxlen=capacity)
        self._resets = deque()
        self._columns: dict[Signal, int] = {}
        self._comparison_cfg = comparisons or {}
        self._comparisons = []
        self._key = None
        self._sequence = 0
        self._paused = True

    def set_paused(self, paused):
        with self._lock:
            self._paused = paused

    def append(self, key, time_s, samples):
        with self._lock:
            if self._key == key:
                return
            if self._key is None or self._key[0] != key[0]:
                self._rows.clear()
                self._resets.clear()
            elif self._key[1] != key[1]:
                self._resets.append(self._sequence + 1)
            previous_size = len(self._columns)
            for channel, value in samples.items():
                if value is not None and channel not in self._columns:
                    self._columns[channel] = len(self._columns)
            if self._comparison_cfg and len(self._columns) != previous_size:
                self._comparisons = _resolve_comparisons(
                    self._comparison_cfg, self._columns
                )
            self._sequence += 1
            self._key = key
            values = [samples.get(channel) for channel in self._columns]
            self._rows.append((self._sequence, time_s, values))
            while self._resets and self._resets[0] < self._rows[0][0]:
                self._resets.popleft()

    def snapshot(self, after=0):
        """Send only new rows, or replace history on row switch or lag."""
        with self._lock:
            first = self._rows[0][0] if self._rows else 0
            replace = after < first or after > self._sequence
            rows = []
            for row in reversed(self._rows):
                if not replace and row[0] <= after:
                    break
                rows.append(row)
            rows.reverse()
            return {
                "first": first,
                "resets": list(self._resets),
                "env": self._key[0] if self._key else None,
                "episode": self._key[1] if self._key else None,
                "paused": self._paused,
                "capacity": self._rows.maxlen,
                "replace": replace,
                "sequence": self._sequence,
                "columns": list(self._columns),
                "comparisons": self._comparisons,
                "rows": rows,
            }
