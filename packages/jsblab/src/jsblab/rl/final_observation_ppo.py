"""Use final pre-reset observations for the PPO timeout value target."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict


class FinalObservationPPO(PPO):
    """rsl-rl PPO with time-limit correction at the rollout boundary."""

    @torch.no_grad()
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict
    ) -> dict[str, torch.Tensor]:
        if "time_outs" not in extras:
            return super().process_env_step(obs, rewards, dones, extras)

        # Leave episode accounting to the parent and apply one value correction.
        rollout_extras = dict(extras)
        timeouts = rollout_extras.pop("time_outs").to(
            device=rewards.device, dtype=torch.bool
        )
        timeouts = timeouts & dones.bool()
        terminated = extras.get("terminated")
        if terminated is not None:
            timeouts &= ~terminated.to(device=rewards.device, dtype=torch.bool)
        if not bool(timeouts.any()):
            return super().process_env_step(obs, rewards, dones, rollout_extras)

        final_obs = extras.get("final_obs")
        if (
            not isinstance(final_obs, TensorDict)
            or final_obs.batch_size != obs.batch_size
        ):
            raise ValueError("PPO timeouts require a full-batch final_obs TensorDict.")

        # Preserve the rollout state of recurrent critics across the extra forward pass.
        hidden_state = self.critic.get_hidden_state()
        try:
            final_values = self.critic(final_obs.to(self.device)).squeeze(-1)
        finally:
            self.critic.reset(hidden_state=hidden_state)
        correction = self.gamma * torch.where(timeouts, final_values, 0.0)
        metrics = super().process_env_step(
            obs, rewards + correction, dones, rollout_extras
        )

        # Keep value corrections out of the reported environment reward.
        intrinsic = metrics.get("Rnd/mean_intrinsic_reward")
        metrics["Training/mean_reward"] = (
            rewards if intrinsic is None else rewards + intrinsic
        )
        if intrinsic is not None:
            metrics["Rnd/mean_extrinsic_reward"] = rewards
        return metrics
