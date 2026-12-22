"""Bounded, batched tracking statistics for setpoint tasks (ENV-022)."""

import math

import torch


class TrackingStatistics:
    """One signed error per channel. Never join separate reset segments."""

    def __init__(
        self,
        *,
        num_envs,
        num_actions,
        device,
        dt,
        tolerances,
        periods=None,
        window_s=10.0,
        stability_s=120.0,
    ):
        self.names = tuple(tolerances)
        periods = periods or {}
        if not self.names or periods.keys() - tolerances.keys():
            raise ValueError("Supply tolerances for every tracking channel.")
        if any(
            not math.isfinite(x) or x <= 0
            for x in (
                dt,
                window_s,
                stability_s,
                *tolerances.values(),
                *periods.values(),
            )
        ):
            raise ValueError(
                "Timing, tolerances and periods must be positive and finite."
            )
        self.dt = dt
        self.window = math.ceil(window_s / dt)
        self.stability_steps = math.ceil(stability_s / dt)
        self.tolerance = torch.tensor(
            list(tolerances.values()), device=device, dtype=torch.float64
        )
        self.period = self.tolerance.new_tensor(
            [periods.get(name, 0) for name in self.names]
        )
        shape = (num_envs, len(self.names))
        zeros = self.tolerance.new_zeros
        self.steps = 0
        self.length = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.initial = zeros(shape)
        self.previous = zeros(shape)
        self.previous_action = zeros((num_envs, num_actions))
        self.last_outside = torch.zeros(shape, device=device, dtype=torch.long)
        self.tail = zeros((self.window, *shape))
        self.tail_sum = zeros(shape)
        self.overshoot = zeros(shape)
        self.displacement = zeros(shape)
        self.inside_run = torch.zeros_like(self.length)
        self.longest_run = torch.zeros_like(self.length)
        self.longest_segment = torch.zeros_like(self.length)
        self.abs_sum = zeros(len(self.names))
        self.square_sum = zeros(len(self.names))
        self.peak = zeros(len(self.names))
        self.hits = zeros(len(self.names))
        self.joint_hits = zeros(())
        self.action_square = zeros(num_actions)
        self.action_pairs = zeros(())
        self.finished = zeros((11, len(self.names)))

    def _wrap(self, value):
        half = self.period / 2
        wrapped = (value + half).remainder(
            torch.where(self.period > 0, self.period, 1.0)
        ) - half
        return torch.where(self.period > 0, wrapped, value)

    def _segments(self, ids):
        length = self.length[ids, None]
        valid = length > 0
        full = length >= self.window
        settled = (length - self.last_outside[ids]) >= self.window
        approach = valid & (self.initial[ids].abs() > self.tolerance)
        # Average per segment so opposite drift and partial resets remain visible.
        bias = self._wrap(self.tail_sum[ids] / self.window)
        oldest = self.tail[self.steps % self.window, ids]
        tail_change = self.initial[ids] + self.displacement[ids] - oldest
        tail_rate = tail_change / (max(self.window - 1, 1) * self.dt)
        entry_step = self.last_outside[ids] + (approach | (self.last_outside[ids] > 0))
        drift = self.displacement[ids] / (length.clamp_min(1) * self.dt)
        return torch.stack(
            (
                valid.expand_as(drift),
                full.expand_as(drift),
                full * bias,
                full * bias.abs(),
                drift.abs(),
                settled,
                settled * entry_step * self.dt,
                approach,
                approach * self.overshoot[ids],
                full * tail_rate,
                full * tail_rate.abs(),
            )
        ).sum(dim=1)

    def reset(self, ids, initial_errors):
        """Close just these rows, then seed the next episode at t=0."""
        self.finished += self._segments(ids)
        self.initial[ids] = initial_errors.double()
        self.previous[ids] = initial_errors.double()
        for value in (
            self.length,
            self.last_outside,
            self.tail_sum,
            self.overshoot,
            self.displacement,
            self.inside_run,
        ):
            value[ids] = 0

    def update(self, errors, actions):
        errors = errors.double()
        actions = actions.double()
        magnitudes = errors.abs()
        self.abs_sum += magnitudes.sum(0)
        self.square_sum += errors.square().sum(0)
        self.peak = torch.maximum(self.peak, magnitudes.amax(0))
        within = magnitudes <= self.tolerance
        joint = within.all(dim=1)
        self.hits += within.sum(0)
        self.joint_hits += joint.sum()
        self.inside_run = (self.inside_run + 1) * joint
        self.longest_run = torch.maximum(self.longest_run, self.inside_run)
        self.displacement += self._wrap(errors - self.previous)
        self.previous.copy_(errors)
        # Use the continuous displacement so crossing the angle cut is not overshoot.
        crossing = -self.initial.sign() * (self.initial + self.displacement)
        self.overshoot = torch.maximum(self.overshoot, crossing)
        previous = self.length > 0
        self.action_square += (
            (actions - self.previous_action).square() * previous[:, None]
        ).sum(0)
        self.action_pairs += previous.sum()
        self.previous_action.copy_(actions)
        slot = self.tail[self.steps % self.window]
        continuous = self.initial + self.displacement
        self.tail_sum += continuous - torch.where(
            (self.length >= self.window)[:, None], slot, 0.0
        )
        slot.copy_(continuous)
        self.steps += 1
        self.length += 1
        self.longest_segment = torch.maximum(self.length, self.longest_segment)
        self.last_outside = torch.where(within, self.last_outside, self.length[:, None])

    def summary(self):
        """Include active rows without finalizing them or changing future results."""
        total = self.steps * len(self.length)
        n = max(total, 1)
        segments = (self.finished + self._segments(slice(None))).T.tolist()
        stats = torch.stack(
            (
                self.tolerance,
                self.abs_sum / n,
                (self.square_sum / n).sqrt(),
                self.peak,
                self.hits / n,
            )
        ).T.tolist()
        channels = {}
        for name, values, row in zip(self.names, stats, segments, strict=True):
            tolerance, mae, rmse, peak, fraction = values
            (
                count,
                full,
                bias,
                abs_bias,
                drift,
                settled,
                settling_time,
                approaches,
                overshoot,
                tail_rate,
                abs_tail_rate,
            ) = row
            channels[name] = {
                "tolerance": tolerance,
                "mae": mae,
                "rmse": rmse,
                "peak_absolute_error": peak,
                "fraction_in_band": fraction,
                "tail_bias": bias / full if full else None,
                "mean_absolute_tail_bias": abs_bias / full if full else None,
                "mean_absolute_drift_per_s": drift / count if count else None,
                "tail_drift_per_s": tail_rate / full
                if full and self.window > 1
                else None,
                "mean_absolute_tail_drift_per_s": abs_tail_rate / full
                if full and self.window > 1
                else None,
                "settled_fraction": settled / count if count else None,
                "mean_settling_time_s": settling_time / settled if settled else None,
                "mean_overshoot": overshoot / approaches if approaches else None,
                "overshoot_segments": int(approaches),
            }
        return {
            "samples": total,
            "segments": int(segments[0][0]),
            "tail_segments": int(segments[0][1]),
            "window_s": self.window * self.dt,
            "channels": channels,
            "joint_fraction_in_band": self.joint_hits.item() / n,
            "action_delta_rms": (self.action_square / self.action_pairs.clamp_min(1))
            .sqrt()
            .tolist()
            if self.action_pairs.item()
            else None,
            "longest_segment_s": self.longest_segment.max().item() * self.dt,
            "longest_joint_hold_s": self.longest_run.max().item() * self.dt,
            "stability_s": self.stability_steps * self.dt,
            "fraction_of_rows_with_sustained_hold": (
                self.longest_run >= self.stability_steps
            )
            .double()
            .mean()
            .item()
            if self.steps >= self.stability_steps
            else None,
        }
