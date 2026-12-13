"""TST-335: reservoir bounds, shortage, refill, ownership and row diagnostics."""

import torch
from jsbsim_torch.dynamics import FuelTankBank
from support import TensorTest


class FuelTests(TensorTest):
    def bank(self, n=1, dtype=torch.float64):
        return FuelTankBank(
            self.tensor([[10.0, 5.0]] * n, dtype),
            self.tensor([[1.0, 0.5]] * n, dtype),
            self.tensor([[[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]] * n, dtype),
            torch.zeros((n, 2, 3, 3), device=self.device, dtype=dtype),
        )

    def test_flow_is_capped_by_available_mass_and_reports_shortage(self):
        result = self.bank(2).limit_flow(
            self.tensor([[2.0, 4.0], [1.0, 0.25]]),
            self.tensor([[10.0, 1.0], [3.0, 0.0]]),
            0.5,
        )
        self.close(result.rate, [[2.0, 1.0], [0.0, 0.0]])
        self.close(result.starved, [[True, False], [True, False]], atol=0, rtol=0)
        self.assertTrue(bool(result.valid.all()))

    def test_refill_clips_capacity_and_conserves_accepted_and_rejected_mass(self):
        contents, amount = self.tensor([[9.0, 1.0]]), self.tensor([[3.0, 0.5]])
        result = self.bank().refill(contents, amount)
        self.close(result.contents, [[10.0, 1.5]])
        self.close(result.accepted, [[1.0, 0.5]])
        self.close(result.rejected, [[2.0, 0.0]])
        self.close(result.accepted + result.rejected, amount)
        self.close(contents, [[9.0, 1.0]])

    def test_invalid_demands_or_contents_do_not_poison_other_rows(self):
        bank = self.bank(3)
        result = bank.limit_flow(
            self.tensor([[2.0, 2.0], [-1.0, 2.0], [2.0, 2.0]]),
            self.tensor([[1.0, 1.0], [1.0, 1.0], [torch.nan, 1.0]]),
            0.1,
        )
        self.close(result.valid, [True, False, False], atol=0, rtol=0)
        self.close(result.rate[:1], [[1.0, 1.0]])
        self.assertTrue(bool(torch.isnan(result.rate[1:]).all()))
        self.assertFalse(
            bool(
                bank.limit_flow(
                    self.tensor([[2.0, 2.0]] * 3), self.tensor([[-1.0, 0.0]] * 3), 0.1
                ).valid.any()
            )
        )
        self.assertFalse(
            bool(
                bank.refill(
                    self.tensor([[2.0, 2.0]] * 3), self.tensor([[torch.inf, 0.0]] * 3)
                ).valid.any()
            )
        )

    def test_stage_projection_accepts_only_declared_roundoff_budget(self):
        bank = self.bank()
        tiny = torch.finfo(torch.float64).eps
        self.assertFalse(
            bool(bank.valid_contents(self.tensor([[-tiny, 5.0 + tiny]])).all())
        )
        self.close(
            bank.canonical_contents(self.tensor([[-tiny, 5.0 + tiny]])), [[0.0, 5.0]]
        )
        self.assertTrue(
            bool(
                torch.isnan(bank.canonical_contents(self.tensor([[-0.01, 2.0]]))).all()
            )
        )

    def test_configuration_and_results_are_owned(self):
        cap, reserve = self.tensor([[10.0, 5.0]]), self.tensor([[1.0, 0.5]])
        locations = self.tensor([[[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
        specific = torch.zeros((1, 2, 3, 3), device=self.device, dtype=torch.float64)
        bank = FuelTankBank(cap, reserve, locations, specific)
        cap.zero_()
        reserve.zero_()
        bank.capacity.zero_()
        bank.unusable.zero_()
        result = bank.limit_flow(
            self.tensor([[2.0, 1.0]]), self.tensor([[100.0, 100.0]]), 1.0
        )
        self.close(result.rate, [[1.0, 0.5]])
        result.rate.zero_()
        self.close(
            bank.limit_flow(
                self.tensor([[2.0, 1.0]]), self.tensor([[100.0, 100.0]]), 1.0
            ).rate,
            [[1.0, 0.5]],
        )

    def test_single_batch_and_float32_agree(self):
        for dtype in (torch.float32, torch.float64):
            bank = self.bank(2, dtype)
            result = bank.limit_flow(
                self.tensor([[2.0, 1.0]] * 2, dtype),
                self.tensor([[100.0, 100.0]] * 2, dtype),
                0.5,
            )
            single = self.bank(dtype=dtype).limit_flow(
                self.tensor([[2.0, 1.0]], dtype),
                self.tensor([[100.0, 100.0]], dtype),
                0.5,
            )
            self.close(result.rate[:1], single.rate, atol=1e-6)
            self.assertEqual(result.rate.dtype, dtype)

    def test_invalid_geometry_and_material_parameters_raise(self):
        locations = self.tensor([[[0.0, 0.0, 0.0]]])
        zero = torch.zeros((1, 1, 3, 3), device=self.device, dtype=torch.float64)
        for cap, reserve in ((0.0, 0.0), (1.0, -1.0), (1.0, 2.0), (torch.nan, 0.0)):
            with self.assertRaises(ValueError):
                FuelTankBank(
                    self.tensor([[cap]]), self.tensor([[reserve]]), locations, zero
                )
        for matrix in (
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ):
            with self.assertRaises(ValueError):
                FuelTankBank(
                    self.tensor([[1.0]]),
                    self.tensor([[0.0]]),
                    locations,
                    self.tensor([[matrix]]),
                )

    def test_wrong_metadata_and_invalid_intervals_raise(self):
        bank = self.bank()
        for dt in (0.0, -1.0, torch.inf):
            with self.assertRaises(ValueError):
                bank.limit_flow(
                    self.tensor([[1.0, 1.0]]), self.tensor([[1.0, 1.0]]), dt
                )
        with self.assertRaises(ValueError):
            bank.limit_flow(self.tensor([1.0, 1.0]), self.tensor([[1.0, 1.0]]), 1.0)
        with self.assertRaises(ValueError):
            bank.refill(
                self.tensor([[1.0, 1.0]]), self.tensor([[1.0, 1.0]], torch.float32)
            )
