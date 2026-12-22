from typing import Any

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from jsblab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from jsblab.utils.spaces import Space


class RslRlVecEnvWrapper(VecEnv):
    def __init__(
        self,
        env: ManagerBasedRlEnv,
        clip_actions: float | None = None,
    ):
        if env.dtype != torch.float32:
            raise ValueError("The rsl-rl flight adapter requires float32 state.")
        self.env = env
        self.clip_actions = clip_actions

        self.num_envs = self.unwrapped.num_envs
        self.device = torch.device(self.unwrapped.device)
        self.max_episode_length = self.unwrapped.max_episode_length
        if self.max_episode_length is None:
            # VecEnv requires an integer. Only the native environment decides resets.
            self.max_episode_length = torch.iinfo(
                self.unwrapped.episode_length_buf.dtype
            ).max
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self._modify_action_space()

        # Reset at the start since rsl_rl does not call reset.
        self.env.reset()

    @property
    def cfg(self) -> ManagerBasedRlEnvCfg:  # ty: ignore[incompatible-property-override]
        return self.unwrapped.cfg

    @property
    def render_mode(self) -> str | None:
        return self.env.render_mode

    @property
    def observation_space(self) -> Space:
        return self.env.observation_space

    @property
    def action_space(self) -> Space:
        return self.env.action_space

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    @property
    def unwrapped(self) -> ManagerBasedRlEnv:
        return self.env.unwrapped

    # Properties.

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        if seed != self.cfg.seed:
            raise ValueError(
                "Construct a new flight environment to change the backend seed."
            )
        return seed

    def _to_tensordict(self, obs_dict: dict[str, Any]) -> TensorDict:
        # TensorDict accepts nested dicts, which its type stubs do not express.
        return TensorDict(
            obs_dict,  # ty: ignore[invalid-argument-type]
            batch_size=[self.num_envs],
        )

    def get_observations(self) -> TensorDict:
        obs_dict = self.unwrapped.get_observations()
        return self._to_tensordict(obs_dict)

    def reset(self) -> tuple[TensorDict, dict]:
        obs_dict, extras = self.env.reset()
        return self._to_tensordict(obs_dict), extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if self.clip_actions is not None:
            actions = torch.where(
                torch.isfinite(actions),
                torch.clamp(actions, -self.clip_actions, self.clip_actions),
                actions,
            )
        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        term_or_trunc = terminated | truncated
        assert isinstance(rew, torch.Tensor)
        assert isinstance(term_or_trunc, torch.Tensor)
        dones = term_or_trunc.to(dtype=torch.long)
        # The native flight environment already classifies a finite task horizon
        # as termination; other explicit truncations still need RL-005 bootstrap.
        extras["time_outs"] = truncated
        extras["final_obs"] = self._to_tensordict(extras["final_obs"])
        return (
            self._to_tensordict(obs_dict),
            rew,
            dones,
            extras,
        )

    def close(self) -> None:
        return self.env.close()

    # Private methods.

    def _modify_action_space(self) -> None:
        if self.clip_actions is None:
            return

        from jsblab.utils.spaces import Box, batch_space

        self.unwrapped.single_action_space = Box(
            shape=(self.num_actions,), low=-self.clip_actions, high=self.clip_actions
        )
        self.unwrapped.action_space = batch_space(
            self.unwrapped.single_action_space, self.num_envs
        )
