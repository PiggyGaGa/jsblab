"""TST-305: dry ISA reference points, continuity, valid envelope and wind."""

import math

import torch
from jsbsim_torch.dynamics.atmosphere import StandardAtmosphere, air_data
from jsbsim_torch.math.rotation import from_euler
from support import TensorTest


class AtmosphereTests(TensorTest):
    def test_sea_level_and_geopotential_layer_values(self):
        atmosphere = StandardAtmosphere(device=self.device, dtype=torch.float64)
        r = atmosphere.geopotential_radius
        sample = atmosphere(
            self.tensor([0.0, r * 11000 / (r - 11000), r * 20000 / (r - 20000)])
        )
        self.close(sample.temperature, [288.15, 216.65, 216.65], atol=1e-8)
        self.close(
            sample.pressure, [101325.0, 22632.040095, 5474.877424], atol=0.02, rtol=0.0
        )
        self.close(sample.density[:1], [1.225], atol=2e-6, rtol=0.0)
        self.close(sample.speed_of_sound[:1], [340.29399], atol=1e-4, rtol=0.0)

    def test_layer_continuity_and_envelope(self):
        atmosphere = StandardAtmosphere(device=self.device, dtype=torch.float64)
        r = atmosphere.geopotential_radius
        height = r * 11000 / (r - 11000)
        values = atmosphere(self.tensor([height - 0.001, height + 0.001]))
        self.assertLess(abs(float(values.pressure[0] - values.pressure[1])), 0.02)
        invalid = atmosphere(self.tensor([-501.0, 80001.0, torch.nan]))
        self.assertFalse(bool(invalid.valid.any()))
        self.assertTrue(bool(torch.isnan(invalid.density).all()))

    def test_air_relative_velocity_with_rotated_wind(self):
        quaternion = from_euler(self.tensor([[0.0, 0.0, math.pi / 2], [0.0, 0.0, 0.0]]))
        result = air_data(
            self.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
            quaternion,
            self.tensor([[0.0, 2.0, 0.0], [0.0, 2.0, 0.0]]),
            self.tensor([1.0, 1.0]),
        )
        self.close(result.velocity_body, [[8.0, 0.0, 0.0], [10.0, -2.0, 0.0]])
        self.close(result.dynamic_pressure, [32.0, 52.0])
        self.close(result.beta, [0.0, -math.atan(0.2)])

    def test_zero_speed_is_flagged_without_undefined_angles(self):
        result = air_data(
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([[1.0, 0.0, 0.0, 0.0]]),
            self.tensor([[0.0, 0.0, 0.0]]),
            self.tensor([1.0]),
        )
        self.assertTrue(bool(result.low_speed.all()))
        self.close(result.alpha, [0.0])
        self.close(result.beta, [0.0])
