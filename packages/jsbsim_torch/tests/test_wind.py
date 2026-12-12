"""TST-321: analytic wind profiles, gust timing, OU transition and moments."""

import math

import torch

from jsbsim_torch.dynamics import CosineGust, GaussianGust, WindField
from jsbsim_torch.sim import CounterRandom
from support import TensorTest


class WindTests(TensorTest):
    def test_steady_and_per_environment_power_law(self):
        velocity = self.tensor([[8., 4., 2.], [8., 4., -1.], [8., 4., 3.]])
        wind = WindField(velocity, self.tensor([10.]*3), self.tensor([.5]*3), self.tensor([2.5]*3))
        velocity.zero_()
        self.close(wind(self.tensor([10., 40., 0.]), self.tensor([0.]*3)), [[8., 4., 2.], [16., 8., -1.], [4., 2., 3.]])
        steady = WindField(self.tensor([[1., 2., 3.]]))
        first = steady(self.tensor([100.]), self.tensor([0.]))
        first.zero_()
        self.close(steady(self.tensor([1.]), self.tensor([99.])), [[1., 2., 3.]])

    def test_cosine_rise_plateau_fall_and_outside_event(self):
        times = [-1., 1., 2., 3., 4., 5., 6., 7.]
        n = len(times)
        gust = CosineGust(self.tensor([[10., -2., 4.]]*n), self.tensor([1.]*n),
                          self.tensor([2.]*n), self.tensor([2.]*n), self.tensor([2.]*n))
        factors = self.tensor([0., 0., .5, 1., 1., 1., .5, 0.])
        self.close(gust(self.tensor(times)), factors[:, None]*self.tensor([[10., -2., 4.]]))
        self.close(gust(self.tensor([8.]*n)), [[0., 0., 0.]]*n)

    def test_ou_decay_identity_and_known_innovation(self):
        gust = GaussianGust(self.tensor([[2., 2., 2.], [1., 1., 1.]]), self.tensor([[3., 3., 3.]]*2))
        memory, zero = self.tensor([[4., -2., 1.]]*2), self.tensor([[0., 0., 0.]]*2)
        self.close(gust.advance(memory, zero, 0.), memory)
        self.close(gust.advance(memory, zero, self.tensor([2., 1.])), memory*math.exp(-1))
        expected = 3*math.sqrt(1-math.exp(-2))
        self.close(gust.advance(zero, self.tensor([[1., -1., 0.]]*2), self.tensor([2., 1.])), [[expected, -expected, 0.]]*2)
        self.close(memory, [[4., -2., 1.]]*2)

    def test_ou_one_step_ensemble_matches_analytic_moments(self):
        n, dt, tau, sigma = 4096, .5, 2., 3.
        gust = GaussianGust(torch.full((n, 3), tau, device=self.device, dtype=torch.float64),
                            torch.full((n, 3), sigma, device=self.device, dtype=torch.float64))
        noise = CounterRandom(76, torch.arange(n, device=self.device)).normal(
            torch.zeros(n, device=self.device, dtype=torch.long), 3, dtype=torch.float64)
        memory = torch.full_like(noise, 2.)
        result = gust.advance(memory, noise, dt)
        expected_mean, expected_var = 2*math.exp(-dt/tau), sigma*sigma*(1-math.exp(-2*dt/tau))
        self.assertLess(abs(float(result.mean())-expected_mean), .1)
        self.assertLess(abs(float(result.var(unbiased=False))-expected_var), .2)

    def test_nonfinite_and_below_ground_queries_are_row_local(self):
        wind = WindField(self.tensor([[1., 2., 3.]]*3))
        result = wind(self.tensor([0., -1., 10.]), self.tensor([0., 0., torch.nan]))
        self.close(result[:1], [[1., 2., 3.]])
        self.assertTrue(bool(torch.isnan(result[1:]).all()))
        gust = GaussianGust(self.tensor([[1., 1., 1.]]*3), self.tensor([[1., 1., 1.]]*3))
        value = gust.advance(self.tensor([[0., 0., 0.]]*3), self.tensor([[0., 0., 0.]]*3), self.tensor([1., -1., torch.nan]))
        self.close(value[:1], [[0., 0., 0.]])
        self.assertTrue(bool(torch.isnan(value[1:]).all()))

    def test_invalid_configuration_and_metadata_raise(self):
        with self.assertRaises(ValueError):
            WindField(self.tensor([[1., 0., 0.]]), self.tensor([0.]), self.tensor([.1]), self.tensor([1.]))
        with self.assertRaises(ValueError):
            CosineGust(self.tensor([[1., 0., 0.]]), self.tensor([0.]), self.tensor([0.]), self.tensor([1.]), self.tensor([1.]))
        with self.assertRaises(ValueError):
            GaussianGust(self.tensor([[0., 1., 1.]]), self.tensor([[1., 1., 1.]]))
        with self.assertRaises(ValueError):
            GaussianGust(self.tensor([[1., 1., 1.]]), self.tensor([[-1., 1., 1.]]))
        gust = GaussianGust(self.tensor([[1., 1., 1.]]), self.tensor([[1., 1., 1.]]))
        with self.assertRaises(ValueError):
            gust.advance(self.tensor([[0., 0., 0.]]), self.tensor([[0., 0., 0.]]), -1.)
        with self.assertRaises(ValueError):
            WindField(self.tensor([[1., 0., 0.]]))(self.tensor([0.], torch.float32), self.tensor([0.]))

    def test_float32_profiles_and_zero_variance_gust(self):
        dtype = torch.float32
        wind = WindField(self.tensor([[2., 0., 1.]], dtype), self.tensor([4.], dtype),
                         self.tensor([.5], dtype), self.tensor([1.], dtype))
        self.close(wind(self.tensor([16.], dtype), self.tensor([0.], dtype)), [[4., 0., 1.]])
        gust = GaussianGust(self.tensor([[1., 1., 1.]], dtype), self.tensor([[0., 0., 0.]], dtype))
        self.close(gust.advance(self.tensor([[1., 2., 3.]], dtype), self.tensor([[9., 8., 7.]], dtype), 1.),
                   self.tensor([[1., 2., 3.]], dtype)*math.exp(-1), atol=3e-7, rtol=3e-7)
