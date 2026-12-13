"""Named per-environment parameters with reset-boundary updates (BKE-025)."""

from types import MappingProxyType

import torch

from ..math._checks import parameter


class BatchedParameters:
    """Views are read-only contracts; writes go through validated cold paths.

    Validators inspect the COMPLETE candidate mapping before any commit, so
    coupled constraints (e.g. lower<=upper) can be enforced transactionally.
    """

    def __init__(self, values):
        if not values or not all(
            isinstance(k, str) and k and k == k.strip() for k in values
        ):
            raise ValueError("Parameters require nonempty named tensors")
        first = next(iter(values.values()))
        if not isinstance(first, torch.Tensor) or first.ndim < 1 or first.shape[0] < 1:
            raise ValueError("Parameters need an environment leading axis")
        self.num_envs = first.shape[0]
        self._values = {}
        for name, value in values.items():
            if (
                not isinstance(value, torch.Tensor)
                or value.ndim < 1
                or value.shape[0] != self.num_envs
            ):
                raise ValueError(f"Parameter {name} has a different batch")
            self._values[name] = parameter(value, reference=first, label=name)
        self._validators = []

    @property
    def views(self):
        return MappingProxyType(self._values)

    def add_validator(self, validator):
        validator(self.views)
        self._validators.append(validator)

    def state_dict(self):
        return {name: value.clone() for name, value in self._values.items()}

    def validate_state(self, values):
        if set(values) != set(self._values):
            raise ValueError("Parameter fields differ from model schema")
        checked = {
            name: parameter(values[name], shape=ref.shape, reference=ref, label=name)
            for name, ref in self._values.items()
        }
        for validate in self._validators:
            validate(MappingProxyType(checked))
        return checked

    def load_state_dict(self, values):
        checked = self.validate_state(values)
        self._commit(checked)

    def _commit(self, checked):
        for name, value in checked.items():
            self._values[name].copy_(value)

    def update(self, updates, env_ids, *, physics_steps, fault_codes):
        ref = next(iter(self._values.values()))
        if (
            not isinstance(env_ids, torch.Tensor)
            or env_ids.dtype != torch.long
            or env_ids.ndim != 1
            or env_ids.device != ref.device
        ):
            raise ValueError("Parameter update needs int64 env_ids on parameter device")
        if (
            not bool(((env_ids >= 0) & (env_ids < self.num_envs)).all())
            or env_ids.unique().numel() != env_ids.numel()
        ):
            raise ValueError("Parameter update indices must be unique and in range")
        for value in (physics_steps, fault_codes):
            if (
                value.shape != (self.num_envs,)
                or value.dtype != torch.long
                or value.device != ref.device
            ):
                raise ValueError(
                    "Boundary clocks/faults require int64 [N] on parameter device"
                )
        if not bool(
            ((physics_steps[env_ids] == 0) & (fault_codes[env_ids] == 0)).all()
        ):
            raise ValueError("Reset selected environments before changing parameters")
        if set(updates) - set(self._values):
            raise KeyError("Unknown parameter update")
        candidate = self.state_dict()
        for name, value in updates.items():
            shape = (env_ids.numel(), *self._values[name].shape[1:])
            candidate[name][env_ids] = parameter(
                value, shape=shape, reference=ref, label=name
            )
        self.load_state_dict(candidate)
