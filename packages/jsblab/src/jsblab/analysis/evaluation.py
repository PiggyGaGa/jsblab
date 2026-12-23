"""Configure tracking evaluation through the existing RecorderManager lifecycle."""

import torch

from jsblab.analysis.tracking import TrackingStatistics
from jsblab.managers import RecorderTerm


class TrackingEvaluationRecorder(RecorderTerm):
    """Record signed physical errors from a concatenated observation group.

    Each channel maps to (column, tolerance, period). Period zero denotes a
    non-periodic quantity. Use committed terminal samples across partial resets.
    """

    def __init__(self, cfg, env, *, channels=None):
        super().__init__(cfg, env)
        channels = cfg.params["channels"] if channels is None else channels
        self.group = cfg.params.get("group", "actor")
        self.columns = [column for column, _, _ in channels.values()]
        self.stats = TrackingStatistics(
            num_envs=env.num_envs,
            num_actions=env.num_actions,
            device=env.device,
            dt=env.step_dt,
            tolerances={
                name: tolerance for name, (_, tolerance, _) in channels.items()
            },
            periods={
                name: period for name, (_, _, period) in channels.items() if period
            },
            window_s=cfg.params.get("window_s", 10.0),
            stability_s=cfg.params.get("stability_s", 120.0),
        )
        self._pending = None
        self.termination_counts: dict[str, torch.Tensor] = {}

    def record_pre_reset(self, env_ids):
        self._pending = env_ids

    def record_post_reset(self, env_ids):
        if self._pending is None:
            self.stats.reset(
                env_ids, self._env.obs_buf[self.group][env_ids][:, self.columns]
            )

    def record_post_step(self):
        extras = self._env.extras
        errors = extras["final_obs"][self.group][:, self.columns]
        self.stats.update(errors, extras["raw_actions"])
        for name, mask in extras["termination_terms"].items():
            count = mask.sum()
            self.termination_counts[name] = self.termination_counts.get(name, 0) + count
        if self._pending is not None:
            ids, self._pending = self._pending, None
            self.record_post_reset(ids)

    def summary(self):
        return {
            "tracking": self.stats.summary(),
            "termination_counts": {
                name: int(count.item())
                for name, count in self.termination_counts.items()
            },
        }
