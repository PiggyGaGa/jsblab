# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted by jsblab from mjlab/envs/types.py.

from typing import TypedDict

import torch

VecEnvObs = dict[str, torch.Tensor]


class ResetExtras(TypedDict):
    log: dict[str, torch.Tensor]
    observation_fault: torch.Tensor


class StepExtras(TypedDict):
    log: dict[str, torch.Tensor]
    final_obs: VecEnvObs
    terminated: torch.Tensor
    truncated: torch.Tensor
    termination_terms: dict[str, torch.Tensor]
    reward_terms: dict[str, torch.Tensor]
    fault_codes: torch.Tensor
    raw_actions: torch.Tensor
    processed_actions: torch.Tensor


VecEnvStepReturn = tuple[VecEnvObs, torch.Tensor, torch.Tensor, torch.Tensor, StepExtras]
