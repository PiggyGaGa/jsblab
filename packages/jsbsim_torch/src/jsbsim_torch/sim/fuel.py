"""Fuel memory, routed deliveries, and transactional RK mass properties."""

import math

import torch

from ..dynamics.fuel import FuelTankBank
from ..dynamics.state import FlightState
from ..math._checks import tensor
from ..profiling import physics_phase
from .composition import (
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
    StageContext,
)


class FuelMassDynamics(CompositeDynamics):
    """Base mass is dry carrier mass; fuel memory is [contents,held_kg_per_s].

    Demand is a pure StageContext -> [N,K] callable sampled before each physics
    substep, before other sampled components. It reads previous held outputs.
    Rates stay fixed during RK, with no automatic engine/thrust scaling.
    """

    def __init__(self, components, tanks, demand, *, model_id, fuel_name="fuel"):
        if not isinstance(tanks, FuelTankBank) or not callable(demand):
            raise TypeError(
                "Fuel composition requires FuelTankBank and a pure demand callback"
            )
        self.tanks, self.demand, self.fuel_name = tanks, demand, fuel_name
        k = tanks.num_tanks

        def fuel_derivative(context):
            rate = context.local_state[:, k:]
            return ComponentOutput(
                derivative=torch.cat((-rate, torch.zeros_like(rate)), -1)
            )

        super().__init__(
            [*components, ContinuousComponent(fuel_name, 2 * k, fuel_derivative)],
            model_id=f"{model_id}/co-moving-fuel/v1",
        )

    def _memory(self, state):
        memory = self.layout.view(state.systems, self.fuel_name)
        return memory[:, : self.tanks.num_tanks], memory[:, self.tanks.num_tanks :]

    def sample_mass(self, state, base):
        contents, rate = self._memory(state)
        return self.tanks.sample_mass(contents, rate, base)

    def validate_state(self, state, base):
        contents, _ = self._memory(state)
        return self.tanks.valid_contents(contents) & self.sample_mass(state, base).valid

    def _prepare_rates(self, context, candidate, contents, dt, mass_valid):
        flow = self.tanks.limit_flow(contents, self.demand(context), dt)
        return torch.where((flow.valid & mass_valid)[:, None], flow.rate, torch.nan)

    @physics_phase("Fuel delivery")
    def prepare_step(self, state, controls, time, base, dt):
        properties = self.sample_mass(state, base)
        context = StageContext(
            state, controls, time, self.layout, self.fuel_name, properties.safe(base)
        )
        contents, _ = self._memory(state)
        candidate = state.clone()
        _, held = self._memory(candidate)
        held.copy_(
            self._prepare_rates(context, candidate, contents, dt, properties.valid)
        )
        return candidate.data

    @physics_phase("Fuel finalization")
    def finalize_step(self, data, base):
        # Correct only integration roundoff at capacity/zero/reserve. Invalid
        # excursions remain NaN for the runtime's row-local fault transaction.
        candidate = FlightState(data.clone())
        contents, rate = self._memory(candidate)
        tolerance = 16 * torch.finfo(data.dtype).eps * self.tanks.capacity
        reserve = self.tanks.unusable
        checked = self.tanks.canonical_contents(contents)
        near_reserve = (rate > 0) & ((checked - reserve).abs() <= tolerance)
        checked = torch.where(near_reserve, reserve, checked)
        contents.copy_(checked)
        rate.copy_(torch.where(checked <= reserve, 0.0, rate))
        return candidate.data


class RoutedFuelMassDynamics(FuelMassDynamics):
    """Allocate engine fuel from same-priority feeds in declared engine order.

    Fuel and per-engine deliveries are held in each physics substep. All
    environments share the feed topology and allocate independently.
    """

    def __init__(
        self,
        components,
        tanks,
        demand,
        feeds,
        *,
        model_id,
        delivery_name="fuel_delivery",
    ):
        feeds = tuple(tuple(feed) for feed in feeds)
        if not feeds:
            raise ValueError("Routed fuel needs at least one consumer.")
        for feed in feeds:
            if (
                not feed
                or len(set(feed)) != len(feed)
                or any(
                    type(index) is not int or not 0 <= index < tanks.num_tanks
                    for index in feed
                )
            ):
                raise ValueError(
                    "Each fuel consumer needs distinct valid feed indices."
                )
        reserve = tanks.unusable
        mask = torch.zeros(
            (len(feeds), tanks.num_tanks), device=reserve.device, dtype=torch.bool
        )
        for engine, feed in enumerate(feeds):
            mask[engine, list(feed)] = True
        self._feeds = tuple(mask.unbind())
        self._reserve = reserve
        self._counts = torch.arange(
            tanks.num_tanks, 0, -1, device=reserve.device, dtype=reserve.dtype
        )
        self.delivery_name = delivery_name

        def hold_delivery(context):
            return ComponentOutput(derivative=torch.zeros_like(context.local_state))

        super().__init__(
            [
                *components,
                ContinuousComponent(delivery_name, len(feeds), hold_delivery),
            ],
            tanks,
            demand,
            model_id=f"{model_id}/routed/v1",
        )

    def validate_state(self, state, base):
        rates = self.layout.view(state.systems, self.delivery_name)
        return super().validate_state(state, base) & (
            torch.isfinite(rates) & (rates >= 0)
        ).all(-1)

    def _prepare_rates(self, context, candidate, contents, dt, mass_valid):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Fuel flow interval must be positive and finite.")
        requested = self.demand(context)
        tensor(
            requested,
            (self.tanks.num_envs, len(self._feeds)),
            contents,
            "Engine demand",
        )
        remaining = (contents - self._reserve).clamp_min(0) / dt
        valid = mass_valid & self.tanks.valid_contents(contents)
        valid &= (torch.isfinite(requested) & (requested >= 0)).all(-1)
        valid &= torch.isfinite(remaining).all(-1)
        total = torch.zeros_like(remaining)
        deliveries = []
        for feed, rate in zip(self._feeds, requested.unbind(-1), strict=True):
            available = torch.where(feed, remaining, 0.0)
            ordered = available.sort(dim=-1).values
            previous = torch.cat(
                (torch.zeros_like(ordered[:, :1]), ordered[:, :-1].cumsum(-1)), -1
            )
            # Invert sum(min(tank_rate_capacity, level)) for an equal-share draw.
            level = ((rate[:, None] - previous) / self._counts).amax(-1, keepdim=True)
            allocation = available.minimum(level.clamp_min(0))
            remaining = (remaining - allocation).clamp_min(0)
            total = total + allocation
            deliveries.append(allocation.sum(-1))
        delivered = torch.stack(deliveries, -1)
        valid &= torch.isfinite(total).all(-1) & torch.isfinite(delivered).all(-1)
        self.layout.view(candidate.systems, self.delivery_name).copy_(
            torch.where(valid[:, None], delivered, torch.nan)
        )
        return torch.where(valid[:, None], total, torch.nan)
