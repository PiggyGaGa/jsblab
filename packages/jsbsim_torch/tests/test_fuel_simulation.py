"""TST-337: variable-mass RK analytics, bounded burn and transactional lifecycle."""

import copy
import math

import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig, Wrench
from jsbsim_torch.dynamics import FuelTankBank
from jsbsim_torch.sim import (
    FAULT_CONTROL,
    FAULT_MODEL,
    ComponentOutput,
    ContinuousComponent,
    FuelMassDynamics,
    SampledComponent,
)
from support import TensorTest


class FuelSimulationTests(TensorTest):
    def runtime(
        self,
        n=1,
        dtype=torch.float64,
        *,
        dt=0.01,
        decimation=1,
        location=2.0,
        reserve=0.0,
        contents=2.0,
        demand=None,
        load=None,
        specific=False,
        extra=(),
    ):
        base = MassProperties(
            self.tensor([2.0] * n, dtype),
            self.tensor([[0.0, 0.0, 0.0]] * n, dtype),
            self.tensor(
                [[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]] * n, dtype
            ),
        )
        eye = (
            torch.eye(3, device=self.device, dtype=dtype)
            .reshape(1, 1, 3, 3)
            .expand(n, 1, 3, 3)
        )
        bank = FuelTankBank(
            self.tensor([[4.0]] * n, dtype),
            self.tensor([[reserve]] * n, dtype),
            self.tensor([[[location, 0.0, 0.0]]] * n, dtype),
            eye if specific else eye * 0,
        )
        components = list(extra)
        if load is not None:
            components.append(ContinuousComponent("load", 0, load))
        model = FuelMassDynamics(
            components,
            bank,
            (lambda c: c.controls) if demand is None else demand,
            model_id=f"synthetic-fuel/{location}/{reserve}/{specific}",
        )
        initial = model.layout.new_state(n, device=self.device, dtype=dtype)
        model.layout.view(initial.systems, "fuel")[:, 0] = contents
        sim = Simulation(
            initial,
            base,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(dt, decimation),
            gravity_ned=torch.zeros((n, 3), device=self.device, dtype=dtype),
        )
        return model, sim

    def test_free_motion_relabels_cg_without_moving_the_body_datum(self):
        model, sim = self.runtime()
        state = sim.read_state()
        state.velocity_body[:, 0] = 1.0
        sim.reset(state=state)
        for _ in range(100):
            sim.step(self.tensor([[0.5]]))
        state = sim.read_state()
        cg = 3 / 3.5
        self.close(sim.mass_properties().mass, [3.5])
        self.close(sim.mass_properties().cg_body, [[cg, 0.0, 0.0]])
        self.close(state.position_ned[:, 0], [1.0 + cg - 1.0], atol=2e-10)
        self.close(state.velocity_body, [[1.0, 0.0, 0.0]])
        self.close(
            state.position_ned - sim.mass_properties().cg_body,
            [[0.0, 0.0, 0.0]],
            atol=2e-10,
        )
        self.close(model.layout.view(state.systems, "fuel"), [[1.5, 0.5]])

    def test_constant_force_uses_stage_mass_and_matches_logarithmic_response(self):
        def force(context):
            return ComponentOutput(
                wrench=Wrench(
                    torch.ones_like(context.state.velocity_body)
                    * self.tensor([[1.0, 0.0, 0.0]]),
                    torch.zeros_like(context.state.omega_body),
                )
            )

        _, sim = self.runtime(load=force)
        for _ in range(100):
            sim.step(self.tensor([[0.5]]))
        state = sim.read_state()
        logarithm = math.log(4 / 3.5)
        self.close(state.velocity_body[:, 0], [2 * logarithm], atol=2e-10)
        position = 4 * (0.5 - 3.5 * logarithm) + 3 / 3.5 - 1.0
        self.close(state.position_ned[:, 0], [position], atol=2e-10)
        self.close(sim.fault_codes, [0], atol=0, rtol=0)

    def test_changing_inertia_co_moving_flux_has_no_spurious_spinup(self):
        def torque(context):
            return ComponentOutput(
                wrench=Wrench(
                    torch.zeros_like(context.state.velocity_body),
                    self.tensor([[0.0, 0.0, 1.0]]),
                )
            )

        _, sim = self.runtime(location=0.0, specific=True, load=torque)
        for _ in range(100):
            sim.step(self.tensor([[0.5]]))
        state = sim.read_state()
        logarithm = math.log(4 / 3.5)
        angle = 4 * (0.5 - 3.5 * logarithm)
        self.close(state.omega_body, [[0.0, 0.0, 2 * logarithm]], atol=2e-10)
        self.close(
            state.quaternion,
            [[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)]],
            atol=2e-10,
        )

    def test_fuel_depletion_and_reserve_both_precisions(self):
        for dtype in (torch.float32, torch.float64):
            model, sim = self.runtime(dtype=dtype, dt=0.1, reserve=0.1, contents=0.2)
            for _ in range(4):
                sim.step(self.tensor([[10.0]], dtype))
            fuel = model.layout.view(sim.read_state().systems, "fuel")
            self.close(fuel, [[0.1, 0.0]], atol=1e-6)
            self.close(sim.mass_properties().mass, [2.1], atol=1e-6)
            self.close(sim.read_mass_sample().mass_dot, [0.0], atol=0, rtol=0)
            self.close(sim.fault_codes, [0], atol=0, rtol=0)

    def test_demand_is_sampled_once_per_physics_substep(self):
        times = []

        def demand(context):
            times.append(context.time.clone())
            return context.controls

        model, sim = self.runtime(dt=0.05, decimation=3, demand=demand)
        sim.step(self.tensor([[1.0]]))
        self.assertEqual(len(times), 3)
        self.close(torch.cat(times), [0.0, 0.05, 0.1])
        self.close(model.layout.view(sim.read_state().systems, "fuel"), [[1.85, 1.0]])
        # Fuel preparation reads the preceding controller output. The first
        # substep has zero demand; later substeps see the held command of one.
        held = SampledComponent("held", 1, 1, lambda c: c.controls)
        coupled, runtime = self.runtime(
            dt=0.05, decimation=3, extra=[held], demand=lambda c: c.system("held")
        )
        runtime.step(self.tensor([[1.0]]))
        self.close(
            coupled.layout.view(runtime.read_state().systems, "fuel"), [[1.9, 1.0]]
        )

    def test_bad_demand_and_controls_roll_back_fuel_and_body_per_row(self):
        memory = SampledComponent("held", 1, 1, lambda c: c.controls)
        model, sim = self.runtime(n=2, extra=[memory])
        before = sim.read_state().data
        sim.step(self.tensor([[0.5], [-1.0]]))
        self.close(sim.fault_codes, [0, FAULT_MODEL], atol=0, rtol=0)
        self.close(sim.read_state().data[1:], before[1:], atol=0, rtol=0)
        sim.reset([1])
        sim.step(self.tensor([[0.5], [torch.nan]]))
        self.close(sim.fault_codes, [0, FAULT_CONTROL], atol=0, rtol=0)
        self.close(
            model.layout.view(sim.read_state().systems, "fuel")[1:], [[2.0, 0.0]]
        )
        self.close(sim.physics_steps, [2, 0], atol=0, rtol=0)

    def test_partial_reset_and_snapshot_replay_restore_derived_properties(self):
        _, sim = self.runtime(n=2)
        rates = self.tensor([[0.5], [1.0]])
        for _ in range(5):
            sim.step(rates)
        saved = sim.state_dict()
        sim.step(rates)
        expected, cg = sim.read_state().data, sim.mass_properties().cg_body
        sim.load_state_dict(saved)
        sim.step(rates)
        self.close(sim.read_state().data, expected, atol=0, rtol=0)
        self.close(sim.mass_properties().cg_body, cg, atol=0, rtol=0)
        sim.reset([1])
        self.close(sim.read_state().data[:1], expected[:1], atol=0, rtol=0)
        self.close(sim.mass_properties().mass[1:], [4.0])
        self.close(sim.physics_steps, [6, 0], atol=0, rtol=0)

    def test_invalid_reset_and_checkpoint_fuel_are_transactionally_rejected(self):
        model, sim = self.runtime(n=2)
        sim.step(self.tensor([[0.5], [0.5]]))
        before = sim.state_dict()
        bad = sim.read_state()
        model.layout.view(bad.systems, "fuel")[1, 0] = -1.0
        with self.assertRaises(ValueError):
            sim.reset(state=bad)
        self.close(sim.read_state().data, before["state"], atol=0, rtol=0)
        fuel_slot = 13 + model.layout.state_slice("fuel").start
        for field, value in (("state", -1.0), ("initial", 5.0)):
            candidate = copy.deepcopy(before)
            candidate[field][1, fuel_slot] = value
            with self.assertRaises(ValueError):
                sim.load_state_dict(candidate)
            self.close(sim.read_state().data, before["state"], atol=0, rtol=0)

    def test_mass_readers_refresh_and_reset_boundary_base_configuration(self):
        _, sim = self.runtime()
        self.close(sim.mass_properties().mass, [4.0])
        self.close(sim.base_mass_properties().mass, [2.0])
        sim.step(self.tensor([[0.5]]))
        sample = sim.read_mass_sample()
        reading = sim.refresh()
        self.close(
            reading["cg_position_velocity_ned"] - reading["velocity_ned"], sample.cg_dot
        )
        sample.mass.zero_()
        sample.cg_dot.zero_()
        self.assertGreater(float(sim.read_mass_sample().mass[0]), 0.0)
        with self.assertRaises(ValueError):
            sim.configure_mass(sim.base_mass_properties())
        sim.reset()
        base = sim.base_mass_properties()
        base.mass[:] = 3.0
        sim.configure_mass(base)
        self.close(sim.base_mass_properties().mass, [3.0])
        self.close(sim.mass_properties().mass, [5.0])
