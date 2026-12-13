"""TST-322: hand-computed point flow, wind frames and flight quantities."""

import math

import torch
from jsbsim_torch import FlightState
from jsbsim_torch.dynamics import (
    FlightEnvironment,
    WindField,
    normalized_rates,
    point_air_velocity,
)
from jsbsim_torch.math.rotation import from_euler
from support import TensorTest


class AuxiliaryTests(TensorTest):
    def test_rotational_point_flow_and_rotated_wind_both_precisions(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                state = FlightState.zeros(2, device=self.device, dtype=dtype)
                state.velocity_body[:] = self.tensor([[10.0, 0.0, 0.0]] * 2, dtype)
                state.omega_body[:] = self.tensor([[0.0, 0.0, 2.0]] * 2, dtype)
                state.data[:, 6:10] = from_euler(
                    self.tensor([[0.0, 0.0, math.pi / 2], [0.0, 0.0, 0.0]], dtype)
                )
                points = self.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]] * 2, dtype)
                wind = self.tensor([[[0.0, 3.0, 0.0]] * 2] * 2, dtype)
                result = point_air_velocity(
                    state, points, self.tensor([[0.0, 0.0, 0.0]] * 2, dtype), wind
                )
                self.close(
                    result,
                    [
                        [[7.0, 2.0, 0.0], [5.0, 0.0, 0.0]],
                        [[10.0, -1.0, 0.0], [8.0, -3.0, 0.0]],
                    ],
                    atol=3e-6 if dtype == torch.float32 else 1e-10,
                    rtol=1e-6 if dtype == torch.float32 else 1e-10,
                )

    def test_common_datum_shift_does_not_change_point_flow(self):
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.omega_body[:] = self.tensor([[0.0, 0.0, 2.0]])
        points, cg, wind = (
            self.tensor([[[1.0, 0.0, 0.0]]]),
            self.tensor([[0.0, 1.0, 0.0]]),
            self.tensor([[[0.0, 0.0, 0.0]]]),
        )
        self.close(point_air_velocity(state, points, cg, wind), [[[2.0, 2.0, 0.0]]])
        offset = self.tensor([[3.0, -2.0, 7.0]])
        self.close(
            point_air_velocity(state, points + offset[:, None], cg + offset, wind),
            [[[2.0, 2.0, 0.0]]],
        )

    def test_normalized_rates_low_speed_and_nonfinite_diagnostics(self):
        omega = self.tensor(
            [[2.0, 4.0, 6.0], [2.0, 4.0, 6.0], [torch.nan, 0.0, 0.0], [1.0, 1.0, 1.0]]
        )
        rates, low = normalized_rates(
            omega,
            self.tensor([10.0, 0.0, 0.0, -1.0]),
            self.tensor([[4.0, 2.0, 4.0]] * 4),
        )
        self.close(rates[:2], [[0.4, 0.4, 1.2], [0.0, 0.0, 0.0]])
        self.close(low, [False, True, True, True], atol=0, rtol=0)
        self.assertTrue(bool(torch.isnan(rates[2:]).all()))

    def test_environment_sea_level_mach_and_pure_owned_samples(self):
        environment = FlightEnvironment(
            self.tensor([0.0]),
            self.tensor([-100.0]),
            WindField(self.tensor([[0.0, 2.0, 0.0]])),
        )
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.velocity_body[:] = self.tensor([[10.0, 0.0, 0.0]])
        state.data[:, 6:10] = from_euler(self.tensor([[0.0, 0.0, math.pi / 2]]))
        before, time = state.data.clone(), self.tensor([3.0])
        sample = environment.sample(state, time)
        self.close(sample.air.speed, [8.0])
        self.close(sample.ground_velocity_ned, [[0.0, 10.0, 0.0]])
        self.close(sample.height_agl, [100.0])
        self.close(sample.atmosphere.temperature, [288.15])
        self.close(sample.mach, [8 / math.sqrt(1.4 * 287.05287 * 288.15)])
        sample.wind_ned.zero_()
        self.close(environment.sample(state, time).wind_ned, [[0.0, 2.0, 0.0]])
        self.close(state.data, before, atol=0, rtol=0)
        self.close(time, [3.0], atol=0, rtol=0)

    def test_local_point_wind_and_additional_held_wind(self):
        field = WindField(
            self.tensor([[4.0, 0.0, 0.0]]),
            self.tensor([10.0]),
            self.tensor([0.5]),
            self.tensor([1.0]),
        )
        environment = FlightEnvironment(self.tensor([10.0]), self.tensor([0.0]), field)
        self.close(
            environment.wind_at(self.tensor([[0.0, 0.0, -30.0]]), self.tensor([0.0])),
            [[8.0, 0.0, 0.0]],
        )
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        result = environment.sample(
            state, self.tensor([0.0]), additional_wind=self.tensor([[1.0, 2.0, 3.0]])
        )
        self.close(result.wind_ned, [[5.0, 2.0, 3.0]])
        self.close(result.air.velocity_body, [[-5.0, -2.0, -3.0]])

    def test_invalid_shapes_and_parameters_raise(self):
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        with self.assertRaises(ValueError):
            point_air_velocity(
                state,
                self.tensor([[0.0, 0.0, 0.0]]),
                self.tensor([[0.0, 0.0, 0.0]]),
                self.tensor([[[0.0, 0.0, 0.0]]]),
            )
        with self.assertRaises(ValueError):
            normalized_rates(
                self.tensor([[0.0, 0.0, 0.0]]),
                self.tensor([1.0]),
                self.tensor([[1.0, 1.0, 1.0]]),
                minimum_speed=0.0,
            )
        with self.assertRaises(ValueError):
            FlightEnvironment(
                self.tensor([0.0]),
                self.tensor([0.0, 1.0]),
                WindField(self.tensor([[0.0, 0.0, 0.0]])),
            )
