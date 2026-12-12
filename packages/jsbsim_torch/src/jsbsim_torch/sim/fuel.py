"""Fuel memory and mass-provider composition with transactional RK lifecycle."""

import torch

from ..dynamics.fuel import FuelTankBank
from ..dynamics.state import FlightState
from .composition import ComponentOutput, CompositeDynamics, ContinuousComponent, StageContext


class FuelMassDynamics(CompositeDynamics):
    """Base mass is dry carrier mass; fuel memory is [contents,held_kg_per_s].

    Demand is a pure StageContext -> [N,K] callable sampled before each physics
    substep, before other sampled components. It reads previous held outputs.
    Rates stay fixed during RK, with no automatic engine/thrust scaling.
    """

    def __init__(self, components, tanks, demand, *, model_id, fuel_name="fuel"):
        if not isinstance(tanks, FuelTankBank) or not callable(demand):
            raise TypeError("Fuel composition requires FuelTankBank and a pure demand callback")
        self.tanks, self.demand, self.fuel_name = tanks, demand, fuel_name
        k = tanks.num_tanks

        def fuel_derivative(context):
            rate = context.local_state[:, k:]
            return ComponentOutput(derivative=torch.cat((-rate, torch.zeros_like(rate)), -1))

        super().__init__([*components, ContinuousComponent(fuel_name, 2*k, fuel_derivative)],
                         model_id=f"{model_id}/co-moving-fuel/v1")

    def _memory(self, state):
        memory = self.layout.view(state.systems, self.fuel_name)
        return memory[:, :self.tanks.num_tanks], memory[:, self.tanks.num_tanks:]

    def sample_mass(self, state, base):
        contents, rate = self._memory(state)
        return self.tanks.sample_mass(contents, rate, base)

    def validate_state(self, state, base):
        contents, _ = self._memory(state)
        return self.tanks.valid_contents(contents) & self.sample_mass(state, base).valid

    def prepare_step(self, state, controls, time, base, dt):
        properties = self.sample_mass(state, base)
        context = StageContext(state, controls, time, self.layout, self.fuel_name, properties.safe(base))
        contents, _ = self._memory(state)
        flow = self.tanks.limit_flow(contents, self.demand(context), dt)
        candidate = state.clone()
        _, held = self._memory(candidate)
        held.copy_(torch.where((flow.valid & properties.valid)[:, None], flow.rate, torch.nan))
        return candidate.data

    def finalize_step(self, data, base):
        # Correct only integration roundoff at capacity/zero/reserve. Invalid
        # excursions remain NaN for the runtime's row-local fault transaction.
        candidate = FlightState(data.clone())
        contents, rate = self._memory(candidate)
        tolerance = 16*torch.finfo(data.dtype).eps*self.tanks.capacity
        reserve = self.tanks.unusable
        checked = self.tanks.canonical_contents(contents)
        near_reserve = (rate > 0) & ((checked-reserve).abs() <= tolerance)
        checked = torch.where(near_reserve, reserve, checked)
        contents.copy_(checked)
        rate.copy_(torch.where(checked <= reserve, 0., rate))
        return candidate.data
