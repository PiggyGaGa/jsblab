"""TST-336: independent mass/rate, open-system momentum and CG kinematics."""

import torch
from jsbsim_torch import FlightState, MassProperties, ModelOutput, Wrench
from jsbsim_torch.dynamics import FuelTankBank
from jsbsim_torch.dynamics.rigid_body import derivative
from support import TensorTest


class DynamicMassTests(TensorTest):
    def setup_mass(self, n=1, dtype=torch.float64, *, specific=False):
        inertia = self.tensor(
            [[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]] * n, dtype
        )
        base = MassProperties(
            self.tensor([2.0] * n, dtype),
            self.tensor([[0.0, 0.0, 0.0]] * n, dtype),
            inertia,
        )
        s = (
            [[0.2, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.4]]
            if specific
            else [[0.0, 0.0, 0.0]] * 3
        )
        bank = FuelTankBank(
            self.tensor([[4.0]] * n, dtype),
            self.tensor([[0.0]] * n, dtype),
            self.tensor([[[2.0, 0.0, 0.0]]] * n, dtype),
            self.tensor([[s]] * n, dtype),
        )
        return base, bank

    def test_known_gross_mass_cg_parallel_axis_and_rates(self):
        base, bank = self.setup_mass()
        sample = bank.sample_mass(self.tensor([[2.0]]), self.tensor([[0.5]]), base)
        self.close(sample.mass, [4.0])
        self.close(sample.cg_body, [[1.0, 0.0, 0.0]])
        self.close(
            sample.inertia, [[[2.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]]
        )
        self.close(sample.mass_dot, [-0.5])
        self.close(sample.cg_dot, [[-0.125, 0.0, 0.0]])
        self.close(
            sample.inertia_dot, [[[0.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, -0.5]]]
        )

    def test_specific_inertia_and_analytical_rate(self):
        base, bank = self.setup_mass(specific=True)
        sample = bank.sample_mass(self.tensor([[2.0]]), self.tensor([[0.5]]), base)
        self.close(
            sample.inertia, [[[2.4, 0.0, 0.0], [0.0, 6.6, 0.0], [0.0, 0.0, 6.8]]]
        )
        self.close(
            sample.inertia_dot,
            [[[-0.1, 0.0, 0.0], [0.0, -0.65, 0.0], [0.0, 0.0, -0.7]]],
        )
        h = 1e-5
        plus = bank.sample_mass(
            self.tensor([[2.0 - 0.5 * h]]), self.tensor([[0.5]]), base
        )
        minus = bank.sample_mass(
            self.tensor([[2.0 + 0.5 * h]]), self.tensor([[0.5]]), base
        )
        self.close((plus.cg_body - minus.cg_body) / (2 * h), sample.cg_dot, atol=2e-10)
        self.close(
            (plus.inertia - minus.inertia) / (2 * h), sample.inertia_dot, atol=2e-10
        )

    def test_cg_position_and_material_velocity_have_distinct_derivatives(self):
        base, bank = self.setup_mass()
        sample = bank.sample_mass(self.tensor([[2.0]]), self.tensor([[0.5]]), base)
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.velocity_body[:] = self.tensor([[3.0, 4.0, 5.0]])
        state.omega_body[:] = self.tensor([[0.0, 0.0, 2.0]])
        output = ModelOutput(Wrench.zeros_like(state), state.systems)
        result = derivative(state, sample, output, torch.zeros_like(state.position_ned))
        self.close(result[:, :3], [[2.875, 4.0, 5.0]])
        self.close(result[:, 3:6], [[8.0, -6.25, 0.0]])
        self.close(result[:, 10:13], [[0.0, 0.0, 0.0]])

    def test_linear_and_angular_momentum_flux_balance(self):
        base, bank = self.setup_mass(specific=True)
        sample = bank.sample_mass(self.tensor([[2.0]]), self.tensor([[0.5]]), base)
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.velocity_body[:] = self.tensor([[3.0, 4.0, 5.0]])
        state.omega_body[:] = self.tensor([[0.2, -0.3, 0.4]])
        force, torque = self.tensor([[1.0, 2.0, -3.0]]), self.tensor([[0.3, -0.2, 0.1]])
        result = derivative(
            state,
            sample,
            ModelOutput(Wrench(force, torque), state.systems),
            torch.zeros_like(force),
        )
        omega, v = state.omega_body, state.velocity_body
        p_dot = sample.mass_dot[:, None] * v + sample.mass[:, None] * (
            result[:, 3:6] + torch.linalg.cross(omega, v)
        )
        local_velocity = v + torch.linalg.cross(
            omega, self.tensor([[2.0, 0.0, 0.0]]) - sample.cg_body
        )
        self.close(p_dot, force - 0.5 * local_velocity)
        h = (sample.inertia @ omega[..., None]).squeeze(-1)
        h_dot = (
            (sample.inertia_dot @ omega[..., None])
            + (sample.inertia @ result[:, 10:13, None])
        ).squeeze(-1)
        h_dot = h_dot + torch.linalg.cross(omega, h)
        flux = (sample.inertia_dot @ omega[..., None]).squeeze(-1)
        self.close(h_dot, torque + flux)

    def test_no_flow_reduces_to_existing_fixed_mass_equations(self):
        base, bank = self.setup_mass()
        sample = bank.sample_mass(self.tensor([[2.0]]), self.tensor([[0.0]]), base)
        fixed = MassProperties(sample.mass, sample.cg_body, sample.inertia)
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.velocity_body[:] = self.tensor([[3.0, 4.0, 5.0]])
        state.omega_body[:] = self.tensor([[0.2, -0.3, 0.4]])
        output = ModelOutput(
            Wrench(self.tensor([[1.0, 2.0, 3.0]]), self.tensor([[0.1, 0.2, 0.3]])),
            state.systems,
        )
        gravity = self.tensor([[0.0, 0.0, 9.80665]])
        self.close(
            derivative(state, sample, output, gravity),
            derivative(state, fixed, output, gravity),
            atol=0,
            rtol=0,
        )

    def test_different_tank_offsets_keep_full_inertia_rate(self):
        """PRF-003, TST-433. Check both arms about a moving, off-axis CG."""
        for dtype in (torch.float32, torch.float64):
            base, _ = self.setup_mass(2, dtype)
            cap = self.tensor([[4.0, 3.0]] * 2, dtype)
            positions = self.tensor([[[2.0, -1.0, 3.0], [-1.0, 4.0, 0.0]]] * 2, dtype)
            eye = torch.eye(3, device=self.device, dtype=dtype)
            specific = self.tensor([[0.25, 0.5]] * 2, dtype)[..., None, None] * eye
            bank = FuelTankBank(cap, torch.zeros_like(cap), positions, specific)
            rates = self.tensor([[0.5, 0.25], [0.0, 0.75]], dtype)
            for fuel in (cap, cap * 0.5):
                sample = bank.sample_mass(fuel, rates, base)
                mass = base.mass + fuel.sum(1)
                center = (fuel[..., None] * positions).sum(1) / mass[:, None]
                arms = positions - center[:, None]
                expected = torch.zeros_like(base.inertia)
                for i in range(2):
                    arm = arms[:, i]
                    radius2 = (arm * arm).sum(-1)
                    shift = radius2[:, None, None] * eye - arm.unsqueeze(
                        2
                    ) @ arm.unsqueeze(1)
                    expected -= rates[:, i, None, None] * (specific[:, i] + shift)
                torch.testing.assert_close(sample.cg_body, center)
                torch.testing.assert_close(sample.inertia_dot, expected)
                torch.testing.assert_close(
                    sample.cg_dot, -(rates[..., None] * arms).sum(1) / mass[:, None]
                )

    def test_invalid_samples_are_row_local_and_safe_fallback_is_explicit(self):
        base, bank = self.setup_mass(3)
        sample = bank.sample_mass(
            self.tensor([[2.0], [-1.0], [2.0]]),
            self.tensor([[0.5], [0.5], [torch.nan]]),
            base,
        )
        self.close(sample.valid, [True, False, False], atol=0, rtol=0)
        self.assertTrue(bool(torch.isnan(sample.cg_body[1:]).all()))
        safe = sample.safe(base)
        self.close(safe.mass, [4.0, 2.0, 2.0])
        self.close(safe.cg_dot, [[-0.125, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.close(safe.valid, sample.valid, atol=0, rtol=0)

    def test_float32_single_batch_and_datum_translation(self):
        for dtype in (torch.float32, torch.float64):
            base, bank = self.setup_mass(2, dtype)
            sample = bank.sample_mass(
                self.tensor([[2.0], [2.0]], dtype),
                self.tensor([[0.5], [0.5]], dtype),
                base,
            )
            single_base, single_bank = self.setup_mass(dtype=dtype)
            single = single_bank.sample_mass(
                self.tensor([[2.0]], dtype), self.tensor([[0.5]], dtype), single_base
            )
            self.close(sample.inertia[:1], single.inertia, atol=1e-6)
            shifted_base = MassProperties(
                base.mass,
                base.cg_body + self.tensor([[3.0, -2.0, 1.0]] * 2, dtype),
                base.inertia,
            )
            shifted_bank = FuelTankBank(
                self.tensor([[4.0]] * 2, dtype),
                self.tensor([[0.0]] * 2, dtype),
                self.tensor([[[5.0, -2.0, 1.0]]] * 2, dtype),
                torch.zeros((2, 1, 3, 3), device=self.device, dtype=dtype),
            )
            shifted = shifted_bank.sample_mass(
                self.tensor([[2.0]] * 2, dtype),
                self.tensor([[0.5]] * 2, dtype),
                shifted_base,
            )
            self.close(shifted.inertia, sample.inertia, atol=1e-6)
            self.close(shifted.cg_dot, sample.cg_dot, atol=1e-6)
