"""Flight-only action term over mjlab's unmodified ActionManager."""

from dataclasses import dataclass

import torch

from jsblab.managers import ActionTerm, ActionTermCfg


@dataclass(kw_only=True)
class NamedControlActionCfg(ActionTermCfg):
    control_names: tuple[str, ...]
    scale: float | dict[str, float | tuple[float, ...]] = 1.0
    offset: float | dict[str, float | tuple[float, ...]] = 0.0
    use_default_offset: bool = False
    """Add each row's initial control, including any solved trim, before clipping."""

    def build(self, env):
        return NamedControlAction(self, env)


class NamedControlAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        layout = self._entity.runtime.controls
        self._slices = [layout.state_slice(name) for name in cfg.control_names]
        self._widths = [item.stop - item.start for item in self._slices]
        self._raw = torch.zeros(
            (env.num_envs, sum(self._widths)), dtype=env.dtype, device=env.device
        )
        self._processed = self._raw.clone()
        from jsblab.utils.string import resolve_field

        self._scale = torch.cat(
            [
                self._raw.new_tensor(value).expand(width)
                for value, width in zip(
                    resolve_field(cfg.scale, cfg.control_names, 1.0),
                    self._widths,
                    strict=True,
                )
            ]
        )
        self._offset = torch.cat(
            [
                self._raw.new_tensor(value).expand(width)
                for value, width in zip(
                    resolve_field(cfg.offset, cfg.control_names, 0.0),
                    self._widths,
                    strict=True,
                )
            ]
        )
        if cfg.use_default_offset:
            self._offset = self._offset + torch.cat(
                [self._entity.default_controls[:, part] for part in self._slices], dim=1
            )
        self._clip = (
            self._raw.new_tensor([[-torch.inf, torch.inf]])
            .expand(self.action_dim, -1)
            .clone()
        )
        if cfg.clip is not None:
            from jsblab.utils.lab_api.string import resolve_matching_names_values

            indices, _, values = resolve_matching_names_values(
                cfg.clip, cfg.control_names
            )
            for index, bounds in zip(indices, values, strict=True):
                offset = sum(self._widths[:index])
                self._clip[offset : offset + self._widths[index]] = (
                    self._raw.new_tensor(bounds)
                )

    @property
    def action_dim(self):
        return self._raw.shape[1]

    @property
    def raw_action(self):
        return self._raw

    @property
    def processed_actions(self):
        """Read-only-by-contract scaled/clipped command, not actuator response."""
        return self._processed

    @property
    def command_bounds(self):
        """Declared processed-command clipping bounds; infinities mean unbounded."""
        return self._clip

    @property
    def clipped_actions(self):
        """Affine scaling alone is not clipping."""
        requested = self._raw * self._scale + self._offset
        return (
            torch.isfinite(requested)
            & torch.isfinite(self._processed)
            & (requested != self._processed)
        )

    def process_actions(self, actions):
        self._raw = actions.clone()
        processed = actions * self._scale + self._offset
        if self.cfg.clip is not None:
            processed = processed.clamp(min=self._clip[:, 0], max=self._clip[:, 1])
        self._processed = torch.where(torch.isfinite(actions), processed, actions)

    def apply_actions(self):
        start = 0
        for target, width in zip(self._slices, self._widths, strict=True):
            self._entity.controls[:, target] = self._processed[:, start : start + width]
            start += width

    def reset(self, env_ids=None):
        self._raw[env_ids] = 0
        self._processed[env_ids] = 0
