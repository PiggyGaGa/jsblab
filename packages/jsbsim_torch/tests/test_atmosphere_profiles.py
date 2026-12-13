"""TST-311: explicit baseline constants, envelope and unchanged ISA default."""

import torch
from jsbsim_torch.dynamics.atmosphere import StandardAtmosphere
from jsbsim_torch.math.units import FT_TO_M, LBF_TO_N
from support import TensorTest


class AtmosphereProfileTests(TensorTest):
    def atmosphere(self, profile):
        return StandardAtmosphere(
            device=self.device, dtype=torch.float64, profile=profile
        )

    def test_jsbsim_sea_level_uses_physical_imperial_boundaries(self):
        model = self.atmosphere("jsbsim")
        result = model(self.tensor([0.0]))
        self.close(result.temperature, [288.15])
        self.close(result.pressure, [2116.228 * LBF_TO_N / FT_TO_M**2])
        self.assertAlmostEqual(model.gas_constant, 8.31432 / 0.0289645)
        self.assertGreater(float(result.pressure[0]), 101325.0)

    def test_jsbsim_temperature_at_native_geopotential_knots(self):
        model = self.atmosphere("jsbsim")
        h = self.tensor([36089.2388, 104986.8766, 232939.6325]) * FT_TO_M
        r = model.geopotential_radius
        geometric = r * h / (r - h)
        self.close(model(geometric).temperature, [216.65, 228.65, 214.65], atol=2e-9)

    def test_isa_default_is_retained_and_profiles_are_distinct(self):
        default = StandardAtmosphere(device=self.device, dtype=torch.float64)
        explicit = self.atmosphere("isa")
        altitude = self.tensor([0.0, 1000.0, 15000.0, 40000.0])
        self.close(default(altitude).pressure, explicit(altitude).pressure)
        self.close(default(self.tensor([0.0])).pressure, [101325.0])
        self.assertFalse(
            torch.equal(
                default(altitude).pressure, self.atmosphere("jsbsim")(altitude).pressure
            )
        )

    def test_profiles_preserve_thermodynamic_identity_and_envelope(self):
        for profile in ("isa", "jsbsim"):
            with self.subTest(profile=profile):
                result = self.atmosphere(profile)(
                    self.tensor([-500.0, 0.0, 1000.0, 40000.0, 80000.0])
                )
                self.assertTrue(bool(result.valid.all()))
                self.assertTrue(
                    bool((result.pressure[1:] < result.pressure[:-1]).all())
                )
                self.close(
                    result.density * result.speed_of_sound.square(),
                    1.4 * result.pressure,
                    atol=2e-8,
                )
                bad = self.atmosphere(profile)(self.tensor([-501.0, 80001.0]))
                self.assertFalse(bool(bad.valid.any()))
                self.assertTrue(bool(torch.isnan(bad.density).all()))
        with self.assertRaises(ValueError):
            self.atmosphere("unknown")
