"""Flight tracking adapter over mjlab's recorder lifecycle (ENV-017/022)."""

import torch

from jsblab.analysis.evaluation import TrackingEvaluationRecorder

from .observations import AIRSPEED_ERROR, ALTITUDE_ERROR, TRACK_ERROR


class FlightEvaluationRecorder(TrackingEvaluationRecorder):
    """Use committed terminal observations and actions even after partial auto-reset."""

    def __init__(self, cfg, env):
        channels = {
            "altitude_ft": (ALTITUDE_ERROR, 150.0, 0.0),
            "ground_track_deg": (TRACK_ERROR, 8.0, 360.0),
        }
        if "airspeed_tolerance_m_s" in cfg.params:
            channels["airspeed_m_s"] = (
                AIRSPEED_ERROR,
                cfg.params["airspeed_tolerance_m_s"],
                0.0,
            )
        super().__init__(cfg, env, channels=channels)
        self.inside = torch.zeros((), dtype=torch.long, device=env.device)

    def record_post_step(self):
        extras = self._env.extras
        errors = extras["final_obs"]["actor"][:, self.columns]
        self.inside += ((errors[:, 0].abs() <= 150) & (errors[:, 1].abs() <= 8)).sum()
        super().record_post_step()

    def summary(self):
        report = super().summary()
        tracking = report["tracking"]
        channels = tracking["channels"]
        return {
            "mean_absolute_altitude_error_ft": channels["altitude_ft"]["mae"],
            "mean_absolute_track_error_deg": channels["ground_track_deg"]["mae"],
            "fraction_within_150_ft_and_8_deg": self.inside.item()
            / max(tracking["samples"], 1),
            "altitude_terminations": report["termination_counts"].get(
                "altitude_limit", 0
            ),
            **report,
        }
