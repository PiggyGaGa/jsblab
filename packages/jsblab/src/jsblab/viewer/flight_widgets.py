# Copyright 2026, The jsblab Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only composition of existing Viser GUI components (VIS-009).

No custom gauges/front-end: use number/vector/checkbox/text, slider and progress
bar handles. Unknown readings never expose the hidden initial zero value.
"""

import math

from jsblab.viewer.flight_telemetry import display_bounds


def available(value):
    if value is None:
        return False
    if isinstance(value, (tuple, list)):
        return len(value) == 3 and all(available(v) for v in value)
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return isinstance(value, str)


class FlightReadingWidget:
    """Glue around public Viser handles, with explicit N/A and range semantics."""

    def __init__(self, gui, label, presentation="number"):
        self.gui, self.label, self.presentation = gui, label, presentation
        self.na = gui.add_text(f"{label} status", initial_value="N/A", disabled=True)
        self.value_handle = None
        self.range_handle = None
        self._kind = None
        self._bounds = None

    def update(self, reading):
        value = reading.value
        valid = available(value)
        if not valid:
            if self.value_handle is not None:
                self.value_handle.visible = False
            if self.range_handle is not None:
                self.range_handle.visible = False
            self.na.value = "N/A"
            self.na.visible = True
            return
        if isinstance(value, bool):
            kind = "boolean"
        elif isinstance(value, (int, float)):
            kind = "number"
        elif isinstance(value, (tuple, list)):
            kind = "vector"
        else:
            kind = "text"
        label = f"{self.label} ({reading.unit})" if reading.unit else self.label
        if self._kind != kind:
            if self.value_handle is not None:
                self.value_handle.remove()
            if kind == "number":
                self.value_handle = self.gui.add_number(
                    label, initial_value=0.0, disabled=True, visible=False
                )
            elif kind == "vector":
                self.value_handle = self.gui.add_vector3(
                    label, initial_value=(0.0, 0.0, 0.0), disabled=True, visible=False
                )
            elif kind == "boolean":
                self.value_handle = self.gui.add_checkbox(
                    label, initial_value=False, disabled=True, visible=False
                )
            else:
                self.value_handle = self.gui.add_text(
                    label, initial_value="", disabled=True, visible=False
                )
            self._kind = kind
        self.value_handle.value = float(value) if kind == "number" else value
        self.value_handle.visible = True
        bounds = display_bounds(reading.bounds) if kind == "number" else None
        if bounds != self._bounds:
            if self.range_handle is not None:
                self.range_handle.remove()
                self.range_handle = None
            self._bounds = bounds
        in_range = bounds is not None and bounds[0] <= value <= bounds[1]
        if self.range_handle is None and bounds is not None:
            if self.presentation == "slider":
                self.range_handle = self.gui.add_slider(
                    label,
                    min=bounds[0],
                    max=bounds[1],
                    step=(bounds[1] - bounds[0]) / 200,
                    initial_value=bounds[0],
                    disabled=True,
                    visible=False,
                )
            elif self.presentation == "ratio":
                self.range_handle = self.gui.add_progress_bar(
                    0.0, animated=False, visible=False
                )
        if self.range_handle is not None:
            if in_range:
                self.range_handle.value = (
                    float(value)
                    if self.presentation == "slider"
                    else 100 * (value - bounds[0]) / (bounds[1] - bounds[0])
                )
            self.range_handle.visible = in_range
        outside = bounds is not None and not in_range
        self.na.value = "Outside declared display range" if outside else ""
        self.na.visible = outside

    def remove(self):
        self.na.remove()
        if self.value_handle is not None:
            self.value_handle.remove()
        if self.range_handle is not None:
            self.range_handle.remove()
