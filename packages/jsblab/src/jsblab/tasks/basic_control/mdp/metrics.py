"""Flight tracking adapter over mjlab's recorder lifecycle (ENV-017/022)."""

import torch

from jsblab.analysis.tracking import TrackingStatistics
from jsblab.managers import RecorderTerm

from .observations import AIRSPEED_ERROR, ALTITUDE_ERROR, TRACK_ERROR


class FlightEvaluationRecorder(RecorderTerm):
    """Use committed terminal observations and actions even after partial auto-reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.columns = [ALTITUDE_ERROR, TRACK_ERROR]
        tolerances = {"altitude_ft": 150.0, "ground_track_deg": 8.0}
        if "airspeed_tolerance_m_s" in cfg.params:
            self.columns.append(AIRSPEED_ERROR)
            tolerances["airspeed_m_s"] = cfg.params["airspeed_tolerance_m_s"]
        self.stats = TrackingStatistics(
            num_envs=env.num_envs,
            num_actions=env.num_actions,
            device=env.device,
            dt=env.step_dt,
            tolerances=tolerances,
            periods={"ground_track_deg": 360.0},
            window_s=cfg.params.get("window_s", 10.0),
            stability_s=cfg.params.get("stability_s", 120.0),
        )
        self._pending = None
        self.inside = torch.zeros((), dtype=torch.long, device=env.device)
        self.altitude_limits = torch.zeros_like(self.inside)

    def record_pre_reset(self, env_ids):
        # JSBSim supplies final_obs and raw_actions in record_post_step.
        self._pending = env_ids

    def record_post_reset(self, env_ids):
        if self._pending is None:
            self.stats.reset(
                env_ids, self._env.obs_buf["actor"][env_ids][:, self.columns]
            )

    def record_post_step(self):
        extras = self._env.extras
        errors = extras["final_obs"]["actor"][:, self.columns]
        self.stats.update(errors, extras["raw_actions"])
        self.inside += ((errors[:, 0].abs() <= 150) & (errors[:, 1].abs() <= 8)).sum()
        limit = extras["termination_terms"].get("altitude_limit")
        if limit is not None:
            self.altitude_limits += limit.sum()
        if self._pending is not None:
            ids, self._pending = self._pending, None
            self.record_post_reset(ids)

    def summary(self):
        tracking = self.stats.summary()
        channels = tracking["channels"]
        return {
            "mean_absolute_altitude_error_ft": channels["altitude_ft"]["mae"],
            "mean_absolute_track_error_deg": channels["ground_track_deg"]["mae"],
            "fraction_within_150_ft_and_8_deg": self.inside.item()
            / max(tracking["samples"], 1),
            "altitude_terminations": self.altitude_limits.item(),
            "tracking": tracking,
        }
