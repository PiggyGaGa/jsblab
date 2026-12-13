"""TST-325: sampled timing, held forces, row rollback and snapshot/reset."""

import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig, Wrench
from jsbsim_torch.sim import (
    FAULT_CONTROL,
    FAULT_MODEL,
    FAULT_STATE,
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
    SampledComponent,
)
from support import TensorTest


class SampledSimulationTests(TensorTest):
    def runtime(self, components, n=2, dtype=torch.float64, dt=0.1):
        model = CompositeDynamics(components, model_id="synthetic-sampled-v1")
        state = model.layout.new_state(n, device=self.device, dtype=dtype)
        props = MassProperties(
            torch.ones(n, device=self.device, dtype=dtype),
            torch.zeros_like(state.position_ned),
            torch.eye(3, device=self.device, dtype=dtype).expand(n, 3, 3),
        )
        sim = Simulation(
            state,
            props,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(dt),
            gravity_ned=torch.zeros_like(state.position_ned),
        )
        return model, sim

    @staticmethod
    def loads(context):
        force = torch.cat(
            (
                context.system("held"),
                torch.zeros_like(context.state.position_ned[:, 1:]),
            ),
            -1,
        )
        return ComponentOutput(wrench=Wrench(force, torch.zeros_like(force)))

    def test_period_phase_and_held_force_match_piecewise_acceleration(self):
        for phase, memory, velocity, position in (
            (0, [1.0, 1.0, 2.0, 2.0], 0.6, 0.1),
            (1, [0.0, 1.0, 1.0, 2.0], 0.4, 0.05),
        ):
            model, sim = self.runtime(
                [
                    SampledComponent("held", 1, 2, lambda c: c.local_state + 1, phase),
                    ContinuousComponent("loads", 0, self.loads),
                ],
                n=1,
            )
            for expected in memory:
                sim.step()
                self.close(
                    model.layout.view(sim.read_state().systems, "held"), [[expected]]
                )
            self.close(sim.read_state().velocity_body[:, 0], [velocity])
            self.close(sim.read_state().position_ned[:, 0], [position])

    def test_same_tick_updates_read_preupdate_values_in_either_order(self):
        components = [
            SampledComponent("a", 1, 1, lambda c: c.local_state + 1),
            SampledComponent("b", 1, 1, lambda c: c.system("a")),
        ]
        for order in (components, components[::-1]):
            model, sim = self.runtime(order, n=1)
            sim.step()
            self.close(model.layout.view(sim.read_state().systems, "a"), [[1.0]])
            self.close(model.layout.view(sim.read_state().systems, "b"), [[0.0]])
            sim.step()
            self.close(model.layout.view(sim.read_state().systems, "b"), [[1.0]])

    def test_invalid_sample_rolls_back_memory_and_only_faulted_row(self):
        component = SampledComponent(
            "held",
            1,
            1,
            lambda c: torch.where(c.controls == 777.0, torch.nan, c.local_state + 1),
        )
        model, sim = self.runtime(
            [component, ContinuousComponent("loads", 0, self.loads)]
        )
        initial = sim.read_state().data
        sim.step(self.tensor([[0.0], [777.0]]))
        self.close(sim.fault_codes, [0, FAULT_MODEL], atol=0, rtol=0)
        self.close(sim.read_state().data[1:], initial[1:], atol=0, rtol=0)
        self.close(model.layout.view(sim.read_state().systems, "held")[:1], [[1.0]])
        self.close(sim.time, [0.1, 0.0])

    def test_continuous_failure_rolls_back_already_computed_sample(self):
        def bad_force(context):
            force = torch.zeros_like(context.state.position_ned)
            force[:, 0] = torch.where(context.controls[:, 0] == 777.0, torch.nan, 0.0)
            return ComponentOutput(wrench=Wrench(force, torch.zeros_like(force)))

        model, sim = self.runtime(
            [
                SampledComponent("held", 1, 1, lambda c: c.local_state + 1),
                ContinuousComponent("bad", 0, bad_force),
            ]
        )
        sim.step(self.tensor([[0.0], [777.0]]))
        self.close(model.layout.view(sim.read_state().systems, "held"), [[1.0], [0.0]])
        self.close(sim.fault_codes, [0, FAULT_MODEL], atol=0, rtol=0)

    def test_nonfinite_integrator_and_controls_preserve_sample_memory(self):
        def explode(context):
            # Scalar-only where branches use the default float dtype, even when
            # controls are float64. Keep the injected derivative finite in the
            # explicit state dtype; dt=10 then overflows the integrator stage.
            huge = torch.full_like(context.local_state, 1e308)
            value = torch.where(context.controls == 777.0, huge, torch.zeros_like(huge))
            return ComponentOutput(derivative=value)

        model, sim = self.runtime(
            [
                SampledComponent("held", 1, 1, lambda c: c.local_state + 1),
                ContinuousComponent("explode", 1, explode),
            ],
            dt=10.0,
        )
        sim.step(self.tensor([[0.0], [777.0]]))
        self.close(model.layout.view(sim.read_state().systems, "held"), [[1.0], [0.0]])
        self.assertTrue(bool((sim.fault_codes[1] & FAULT_STATE) != 0))
        sim.reset([1])
        sim.step(self.tensor([[0.0], [torch.nan]]))
        self.assertTrue(bool((sim.fault_codes[1] & FAULT_CONTROL) != 0))
        self.close(model.layout.view(sim.read_state().systems, "held")[1:], [[0.0]])

    def test_partial_reset_snapshot_replay_and_owned_ticks(self):
        model, sim = self.runtime(
            [
                SampledComponent("held", 1, 2, lambda c: c.local_state + 1),
                ContinuousComponent("loads", 0, self.loads),
            ]
        )
        for _ in range(3):
            sim.step()
        saved = sim.state_dict()
        sim.step()
        expected = sim.read_state().data
        sim.load_state_dict(saved)
        sim.step()
        self.close(sim.read_state().data, expected, atol=0, rtol=0)
        healthy = sim.read_state().data[:1].clone()
        sim.reset([1])
        self.close(sim.read_state().data[:1], healthy, atol=0, rtol=0)
        self.close(model.layout.view(sim.read_state().systems, "held")[1:], [[0.0]])
        self.close(sim.physics_steps, [4, 0], atol=0, rtol=0)
        sim.physics_steps.zero_()
        self.close(sim.physics_steps, [4, 0], atol=0, rtol=0)

    def test_schedule_identity_invalid_declarations_and_output_shape(self):
        a, sim = self.runtime(
            [SampledComponent("held", 1, 2, lambda c: c.local_state + 1)]
        )
        b, other = self.runtime(
            [SampledComponent("held", 1, 3, lambda c: c.local_state + 1)]
        )
        self.assertNotEqual(a.model_id, b.model_id)
        with self.assertRaises(ValueError):
            other.load_state_dict(sim.state_dict())
        for width, period, phase in ((0, 1, 0), (1, 0, 0), (1, True, 0), (1, 2, 2)):
            with (
                self.subTest(width=width, period=period, phase=phase),
                self.assertRaises(ValueError),
            ):
                SampledComponent("x", width, period, lambda c: c.local_state, phase)
        _, bad = self.runtime(
            [SampledComponent("held", 1, 1, lambda c: c.state.position_ned)]
        )
        with self.assertRaises(ValueError):
            bad.step()

    def test_float32_sampled_force(self):
        _, sim = self.runtime(
            [
                SampledComponent("held", 1, 2, lambda c: c.local_state + 1),
                ContinuousComponent("loads", 0, self.loads),
            ],
            n=1,
            dtype=torch.float32,
        )
        for _ in range(4):
            sim.step()
        self.close(sim.read_state().position_ned[:, 0], [0.1], atol=2e-6, rtol=2e-6)
