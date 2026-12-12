# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/utils/buffers/circular_buffer.py.

"""Batched circular history with row-local backfill."""

from __future__ import annotations

import torch


class CircularBuffer:
    """Keep time-first storage and return chronological batch-first snapshots."""

    def __init__(self, max_len: int, batch_size: int, device: torch.device) -> None:
        if max_len < 1:
            raise ValueError("History must retain at least one frame.")
        self._max_len = max_len
        self._batch_size = batch_size
        self._indices = torch.arange(max_len, device=device)
        self._pointer = -1
        self._buffer: torch.Tensor | None = None

    def append(self, data: torch.Tensor) -> None:
        """Advance the shared pointer and write one frame per row."""
        if data.shape[0] != self._batch_size:
            raise ValueError(f"Expected {self._batch_size} rows, got {data.shape[0]}.")
        next_pointer = (self._pointer + 1) % self._max_len
        if self._buffer is None:
            self._buffer = data.unsqueeze(0).expand(self._max_len, *data.shape).clone()
        else:
            self._buffer[next_pointer] = data
        self._pointer = next_pointer

    def backfill(self, data: torch.Tensor, batch_ids: torch.Tensor) -> None:
        """Replace selected rows with their first frame without advancing time."""
        if self._buffer is None:
            raise RuntimeError("Append the initial full-batch frame before backfill.")
        self._buffer[:, batch_ids] = data[batch_ids].unsqueeze(0)

    def oldest_frames(self, count: int) -> torch.Tensor:
        """Return an owned [N,count,...] snapshot in chronological order."""
        if self._buffer is None:
            raise RuntimeError("Append the initial full-batch frame before reading history.")
        start = (self._pointer + 1) % self._max_len
        indices = (self._indices[:count] + start) % self._max_len
        return self._buffer.index_select(0, indices).transpose(0, 1)
