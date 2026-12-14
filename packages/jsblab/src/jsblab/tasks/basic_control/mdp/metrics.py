"""Basic-control metrics; relocated without numerical changes (ENV-017)."""

import torch

from jsblab.managers import RecorderTerm


class FlightEvaluationRecorder(RecorderTerm):
    """Flight acceptance metrics using the copied recorder lifecycle."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.totals = torch.zeros(4, dtype=torch.float64, device=env.device)
        self.transitions = 0

    def record_post_step(self):
        extras = self._env.extras
        altitude, track = extras["final_obs"]["actor"][:, -2:].abs().unbind(-1)
        self.totals += torch.stack(
            (
                altitude.sum(),
                track.sum(),
                ((altitude <= 150) & (track <= 8)).sum(),
                extras["termination_terms"]
                .get("altitude_limit", torch.zeros_like(altitude, dtype=torch.bool))
                .sum(),
            )
        )
        self.transitions += self.num_envs

    def summary(self):
        altitude, track, inside, terminated = self.totals.tolist()
        denominator = max(1, self.transitions)
        return {
            "mean_absolute_altitude_error_ft": altitude / denominator,
            "mean_absolute_track_error_deg": track / denominator,
            "fraction_within_150_ft_and_8_deg": inside / denominator,
            "altitude_terminations": int(terminated),
        }
