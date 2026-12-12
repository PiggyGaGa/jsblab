"""Shared standard-library unittest utilities; device selection is explicit."""

import os
import unittest

import torch


class TensorTest(unittest.TestCase):
    device = torch.device(os.environ.get("JSBSIM_TORCH_TEST_DEVICE", "cpu"))

    def tensor(self, value, dtype=torch.float64):
        return torch.tensor(value, device=self.device, dtype=dtype)

    def close(self, actual, expected, *, atol=1e-10, rtol=1e-10):
        if not isinstance(expected, torch.Tensor):
            expected = self.tensor(expected, dtype=actual.dtype)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
