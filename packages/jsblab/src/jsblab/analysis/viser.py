"""Publish live charts through Viser's existing GUI connection (VIS-020/021)."""

import json
import time
from html import escape
from importlib.resources import files

from .signals import SignalHistory, sample_signals


def _workspace():
    """Embed trusted package resources once, separately from changing signal data."""
    root = files("jsblab.analysis")
    page = root.joinpath("index.html").read_text(encoding="utf-8")
    for name in ("style.css", "signals.js"):
        page = page.replace(
            f"__{name}__", root.joinpath(name).read_text(encoding="utf-8")
        )
    return (
        '<div id="jsblab-live" popover="manual">'
        f'<iframe title="Live Analysis" srcdoc="{escape(page)}" '
        'style="display:block;width:100%;height:100%;border:0"></iframe></div>'
    )


def _data(name, value):
    # Never interpolate user-provided labels as HTML or executable script.
    payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
    return f'<span hidden id="jsblab-{name}">{escape(payload, quote=False)}</span>'


class LiveAnalysis:
    """One writer on the viewer thread. Viser owns transport and client replay."""

    def __init__(self, gui, capacity, comparisons=None):
        self.history = SignalHistory(capacity, comparisons)
        self._start_step = None
        self._last_step = None
        self._last_status = None
        self._heartbeat = 0.0
        self._sequence = 0
        # Viser retains the latest content of each handle for late clients.
        # Update only the current block instead of retransmitting the full history.
        # One spare block covers a window spanning two partial blocks.
        self._size = max(8, (capacity + 31) // 32)
        count = (capacity + self._size - 1) // self._size + 1
        self._blocks = [gui.add_html("") for _ in range(count)]
        self._meta = gui.add_html("")
        self._page = gui.add_html(_workspace())

    def update(self, env, index, paused):
        step = (index, env.common_step_counter)
        now = time.monotonic()
        if step != self._last_step:
            # Checkpoints can restore a nonzero global counter. Start our clock
            # at the first sample and keep it running across episode resets.
            if self._start_step is None:
                self._start_step = env.common_step_counter
            time_s = (env.common_step_counter - self._start_step) * env.step_dt
            key, samples = sample_signals(env, index)
            self.history.append(key, time_s, samples)
            self._last_step = step
        elif paused == self._last_status and now < self._heartbeat:
            return

        self.history.set_paused(paused)
        start = self._sequence // self._size * self._size
        packet = self.history.snapshot(start)
        rows = packet.pop("rows")
        if packet["sequence"] != self._sequence:
            if packet["first"] > self._sequence and self._sequence:
                for block in self._blocks:
                    if block.content:
                        block.content = ""
            slot = (self._sequence // self._size) % len(self._blocks)
            self._blocks[slot].content = _data(f"block-{slot}", rows)
            self._sequence = packet["sequence"]

        self._last_status = paused
        self._heartbeat = now + 2
        packet.update(size=self._size, slots=len(self._blocks), heartbeat=now)
        self._meta.content = _data("meta", packet)

    def reset(self):
        # Manual reset can happen while paused, with an unchanged step counter.
        self._last_step = None

    def close(self):
        for handle in (self._page, self._meta, *self._blocks):
            handle.remove()
