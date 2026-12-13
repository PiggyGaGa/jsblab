"""TST-301: physical conversion factors, affine temperatures, invalid dimensions."""

import torch
from jsbsim_torch.math.units import convert
from support import TensorTest


class UnitTests(TensorTest):
    def test_known_si_values(self):
        for source, target, value, expected in (
            ("FT", "M", 10.0, 3.048),
            ("LBS", "KG", 2.0, 0.90718474),
            ("LBF", "N", 1.0, 4.4482216152605),
            ("SLUG*FT2", "KG*M2", 1.0, 1.3558179483314004),
            ("SLUG/FT3", "KG/M3", 1.0, 515.3788183931961),
            ("C", "K", 0.0, 273.15),
            ("R", "K", 518.67, 288.15),
            ("KTS", "M/S", 3600.0, 1852.0),
        ):
            with self.subTest(unit=source):
                self.assertAlmostEqual(
                    convert(value, source, target), expected, places=9
                )

    def test_tensor_round_trip_preserves_dtype_and_device(self):
        for dtype in (torch.float32, torch.float64):
            source = self.tensor([-40.0, 0.0, 100.0], dtype)
            kelvin = convert(source, "C", "K")
            self.assertEqual(kelvin.device, source.device)
            self.assertEqual(kelvin.dtype, dtype)
            self.close(convert(kelvin, "K", "C"), source, atol=2e-5, rtol=1e-6)

    def test_rejects_unknown_units_and_cross_dimensions(self):
        for source, target in (("FT", "N"), ("LBS", "LBF"), ("unknown", "M")):
            with self.assertRaises(ValueError):
                convert(1.0, source, target)
        with self.assertRaises(TypeError):
            convert(self.tensor([1], torch.long), "FT", "M")
