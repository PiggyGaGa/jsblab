"""TST-315: named memory, coupled stages, output contracts, reset and replay."""

import torch
from jsbsim_torch import (
    FlightState,
    MassProperties,
    Simulation,
    SimulationConfig,
    Wrench,
)
from jsbsim_torch.dynamics import ThrustArray
from jsbsim_torch.sim import (
    FAULT_MODEL,
    ComponentOutput,
    CompositeDynamics,
    ContinuousComponent,
    StateLayout,
)
from support import TensorTest


class CompositionTests(TensorTest):
    def simulation(self, model, state, *, dt=0.005, decimation=10):
        n = state.data.shape[0]
        props = MassProperties(
            torch.ones(n, device=self.device, dtype=state.data.dtype),
            torch.zeros_like(state.position_ned),
            torch.eye(3, device=self.device, dtype=state.data.dtype).expand(n, 3, 3),
        )
        return Simulation(
            state,
            props,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(dt, decimation),
            gravity_ned=torch.zeros_like(state.position_ned),
        )

    def cascade(self, n=3, *, reverse=False, fault=False):
        rates = self.tensor([[1.0], [2.0], [3.0]])[:n]

        def drive(context):
            value = -rates * context.local_state
            if fault:
                value = torch.where(context.controls[:, :1] == 777.0, torch.nan, value)
            return ComponentOutput(derivative=value)

        def response(context):
            value = context.local_state
            force = torch.cat(
                (value, torch.zeros_like(context.state.position_ned[:, 1:])), -1
            )
            return ComponentOutput(
                derivative=rates * (context.system("drive") - value),
                wrench=Wrench(force, torch.zeros_like(force)),
            )

        parts = [
            ContinuousComponent("drive", 1, drive),
            ContinuousComponent("response", 1, response),
        ]
        model = CompositeDynamics(
            parts[::-1] if reverse else parts, model_id="synthetic-cascade-v1"
        )
        state = model.layout.new_state(n, device=self.device, dtype=torch.float64)
        model.layout.view(state.systems, "drive").fill_(1.0)
        return model, state

    def test_held_mapping_lifetime_and_stage_evaluation(self):
        """PRF-003, TST-433. Reuse only pure control work, never state derivatives."""
        commands = StateLayout([("drive", 1)])
        inputs, stages, rotations = [], [], []

        def project(controls, layout):
            inputs.append(controls.clone())
            return layout.view(controls, "drive") * 2

        def evaluate(context):
            force = context.map_controls(project, commands)
            stages.append(context.local_state.clone())
            rotations.append((context.state.body_to_ned, context.state.body_to_ned))
            return ComponentOutput(derivative=force - context.local_state)

        model = CompositeDynamics(
            [ContinuousComponent("filter", 1, evaluate)], model_id="held-test"
        )
        state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        state.omega_body[:, 2] = 0.5
        sim = self.simulation(model, state, decimation=3)
        controls = self.tensor([[1.0], [2.0]])
        sim.step(controls)
        self.assertEqual(len(inputs), 1)
        self.assertEqual(len(stages), 12)
        self.assertFalse(torch.equal(stages[0], stages[1]))
        self.assertTrue(all(a is b for a, b in rotations))
        self.assertFalse(torch.equal(rotations[0][0], rotations[1][0]))
        self.assertEqual(len({id(matrix) for matrix, _ in rotations}), 12)
        controls[:] = self.tensor([[3.0], [torch.nan]])
        sim.step(controls)
        self.assertEqual(len(inputs), 2)
        self.close(inputs[1], [[3.0], [0.0]])
        self.assertEqual(len(stages), 24)
        # Calls outside step, including trim, must observe fresh input.
        controls.fill_(1.0)
        sim.initial_rates(state, controls)
        controls.fill_(4.0)
        sim.initial_rates(state, controls)
        self.assertEqual(len(inputs), 4)
        self.close(inputs[-1], [[4.0], [4.0]])

    def test_layout_names_widths_views_and_immutability(self):
        layout = StateLayout({"actuator": 2, "force_only": 0, "shaft": 1})
        self.assertEqual(layout.size, 3)
        self.assertEqual(layout.state_slice("shaft"), slice(2, 3))
        state = layout.new_state(2, device=self.device, dtype=torch.float64)
        layout.view(state.systems, "actuator")[:] = self.tensor(
            [[1.0, 2.0], [3.0, 4.0]]
        )
        self.close(state.systems, [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]])
        self.assertEqual(layout.view(state.systems, "force_only").shape, (2, 0))
        self.close(state.quaternion, [[1.0, 0.0, 0.0, 0.0]] * 2)
        with self.assertRaises(AttributeError):
            layout.size = 10
        with self.assertRaises(KeyError):
            layout.view(state.systems, "unknown")
        with self.assertRaises(ValueError):
            layout.view(self.tensor([[0.0, 0.0]]), "actuator")

    def test_invalid_declarations_and_missing_model_identifier(self):
        for fields in (
            [("x", 1), ("x", 2)],
            [("x", -1)],
            [("x", True)],
            [(" ", 1)],
            [("x", 0.5)],
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                StateLayout(fields)
        with self.assertRaises(TypeError):
            ContinuousComponent("x", 1, None)
        with self.assertRaises(ValueError):
            CompositeDynamics([], model_id="")
        with self.assertRaises(TypeError):
            CompositeDynamics([lambda context: None], model_id="bad-v1")

    def test_empty_and_stateless_components_do_not_create_hidden_state(self):
        model = CompositeDynamics([], model_id="empty-v1")
        state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        output = model(state, self.tensor([[], []]), self.tensor([0.0, 0.0]))
        self.assertEqual(output.systems_dot.shape, (2, 0))
        self.close(output.wrench.force_body, [[0.0, 0.0, 0.0]] * 2)
        noop = CompositeDynamics(
            [ContinuousComponent("noop", 0, lambda c: ComponentOutput())],
            model_id="noop-v1",
        )
        self.assertEqual(
            noop(
                state, self.tensor([[], []]), self.tensor([0.0, 0.0])
            ).systems_dot.shape,
            (2, 0),
        )

    def test_wrenches_sum_and_outputs_do_not_alias_inputs(self):
        def first(context):
            return ComponentOutput(
                wrench=Wrench(
                    context.controls[:, :3], torch.zeros_like(context.state.omega_body)
                )
            )

        def second(context):
            return ComponentOutput(
                wrench=Wrench(
                    torch.zeros_like(context.state.position_ned),
                    context.controls[:, :3],
                )
            )

        model = CompositeDynamics(
            [
                ContinuousComponent("force", 0, first),
                ContinuousComponent("moment", 0, second),
            ],
            model_id="abstract-loads-v1",
        )
        state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        controls = self.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 2.0]])
        before = controls.clone()
        output = model(state, controls, self.tensor([0.0, 0.0]))
        self.close(output.wrench.force_body, before)
        self.close(output.wrench.moment_body, before)
        output.wrench.force_body.zero_()
        self.close(controls, before)

    def test_coupled_systems_and_body_force_match_analytic_cascade(self):
        model, state = self.cascade()
        sim = self.simulation(model, state)
        for _ in range(20):
            sim.step()
        result = sim.read_state()
        rates = self.tensor([[1.0], [2.0], [3.0]])
        decay = torch.exp(-rates)
        self.close(model.layout.view(result.systems, "drive"), decay, atol=2e-9)
        self.close(
            model.layout.view(result.systems, "response"), rates * decay, atol=2e-9
        )
        self.close(
            result.velocity_body[:, :1], (1 - (1 + rates) * decay) / rates, atol=2e-9
        )
        self.close(
            result.position_ned[:, :1],
            1 / rates - (2 - (rates + 2) * decay) / rates.square(),
            atol=2e-9,
        )

    def test_component_order_preserves_named_physics_but_changes_snapshot_identity(
        self,
    ):
        first, state_a = self.cascade(1)
        second, state_b = self.cascade(1, reverse=True)
        self.assertNotEqual(first.model_id, second.model_id)
        a, b = self.simulation(first, state_a), self.simulation(second, state_b)
        for _ in range(3):
            a.step()
            b.step()
        self.close(a.read_state().data[:, :13], b.read_state().data[:, :13])
        for name in ("drive", "response"):
            self.close(
                first.layout.view(a.read_state().systems, name),
                second.layout.view(b.read_state().systems, name),
            )
        with self.assertRaises(ValueError):
            b.load_state_dict(a.state_dict())

    def test_nonfinite_component_isolation_and_all_named_state_reset(self):
        model, state = self.cascade(2, fault=True)
        sim = self.simulation(model, state, dt=0.01, decimation=1)
        controls = self.tensor([[0.0], [777.0]])
        sim.step(controls)
        self.close(sim.fault_codes, [0, FAULT_MODEL], atol=0, rtol=0)
        self.close(sim.time, [0.01, 0.0])
        before_healthy = sim.read_state().data[0].clone()
        controls.zero_()
        sim.reset([1])
        reset_state = sim.read_state()
        self.close(reset_state.data[0], before_healthy)
        self.close(model.layout.view(reset_state.systems, "drive")[1:], [[1.0]])
        self.close(model.layout.view(reset_state.systems, "response")[1:], [[0.0]])
        sim.step(controls)
        self.assertFalse(bool(sim.fault_codes.any()))
        self.close(sim.time, [0.02, 0.01])

    def test_missing_misshaped_and_wrong_dtype_derivatives_raise(self):
        cases = (
            lambda c: ComponentOutput(),
            lambda c: ComponentOutput(
                derivative=torch.zeros_like(c.state.position_ned)
            ),
            lambda c: ComponentOutput(derivative=c.local_state.to(torch.float32)),
        )
        for callback in cases:
            model = CompositeDynamics(
                [ContinuousComponent("state", 1, callback)], model_id="invalid-v1"
            )
            state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
            with self.subTest(callback=callback), self.assertRaises(ValueError):
                model(state, self.tensor([[], []]), self.tensor([0.0, 0.0]))
        model = CompositeDynamics(
            [ContinuousComponent("bad", 0, lambda c: None)],
            model_id="invalid-output-v1",
        )
        with self.assertRaises(TypeError):
            model(
                FlightState.zeros(2, device=self.device, dtype=torch.float64),
                self.tensor([[], []]),
                self.tensor([0.0, 0.0]),
            )

    def test_stage_input_and_force_batch_contracts(self):
        def wrong_wrench(context):
            return ComponentOutput(
                wrench=Wrench(
                    self.tensor([[1.0, 0.0, 0.0]]), self.tensor([[0.0, 0.0, 0.0]])
                )
            )

        model = CompositeDynamics(
            [ContinuousComponent("force", 0, wrong_wrench)], model_id="bad-force-v1"
        )
        state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        with self.assertRaises(ValueError):
            model(state, self.tensor([[], []]), self.tensor([0.0, 0.0]))
        model = CompositeDynamics([], model_id="empty-v1")
        with self.assertRaises(ValueError):
            model(state, self.tensor([0.0, 0.0]), self.tensor([0.0, 0.0]))
        with self.assertRaises(ValueError):
            model(state, self.tensor([[], []]), self.tensor([0.0]))
        with self.assertRaises(ValueError):
            model(
                FlightState.zeros(
                    2, num_systems=1, device=self.device, dtype=torch.float64
                ),
                self.tensor([[], []]),
                self.tensor([0.0, 0.0]),
            )

    def test_snapshot_resume_includes_all_component_memory(self):
        model, state = self.cascade(1)
        sim = self.simulation(model, state)
        sim.step()
        saved = sim.state_dict()
        sim.step()
        expected = sim.read_state().data
        sim.load_state_dict(saved)
        sim.step()
        self.close(sim.read_state().data, expected)
        self.assertIn(model.layout.fingerprint, saved["model_id"])

    def test_float32_coupled_state_and_force_match_analytic_decay(self):
        def decay(context):
            value = context.local_state
            force = torch.cat(
                (value, torch.zeros_like(context.state.position_ned[:, 1:])), -1
            )
            return ComponentOutput(
                derivative=-value, wrench=Wrench(force, torch.zeros_like(force))
            )

        model = CompositeDynamics(
            [ContinuousComponent("decay", 1, decay)], model_id="synthetic-f32-decay-v1"
        )
        state = model.layout.new_state(2, device=self.device, dtype=torch.float32)
        model.layout.view(state.systems, "decay").fill_(1.0)
        sim = self.simulation(model, state, dt=0.01, decimation=10)
        for _ in range(10):
            sim.step()
        expected = torch.exp(self.tensor([-1.0, -1.0], torch.float32))[:, None]
        result = sim.read_state()
        self.close(result.systems, expected, atol=3e-6, rtol=3e-6)
        self.close(result.position_ned[:, :1], expected, atol=3e-6, rtol=3e-6)
        self.close(result.velocity_body[:, :1], 1 - expected, atol=3e-6, rtol=3e-6)

    def test_runtime_mass_updates_reach_force_components(self):
        geometry = ThrustArray(
            self.tensor([[[1.0, 0.0, 0.0]]] * 2), self.tensor([[[0.0, 1.0, 0.0]]] * 2)
        )
        component = ContinuousComponent(
            "force",
            0,
            lambda context: ComponentOutput(
                wrench=geometry.evaluate(
                    context.controls, context.mass_properties.cg_body
                )
            ),
        )
        model = CompositeDynamics([component], model_id="abstract-offset-force-v1")
        state = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        sim = self.simulation(model, state, dt=0.1, decimation=1)
        changed = MassProperties(
            self.tensor([2.0]),
            self.tensor([[0.0, 1.0, 0.0]]),
            torch.eye(3, device=self.device, dtype=torch.float64)[None],
        )
        sim.configure_mass(changed, [1])
        sim.step(self.tensor([[1.0], [1.0]]))
        self.close(sim.read_state().omega_body[:, 2], [-0.1, 0.0])
        self.close(sim.read_state().velocity_body[1:, :1], [[0.05]])
        with self.assertRaises(ValueError):
            model(state, self.tensor([[1.0], [1.0]]), self.tensor([0.0, 0.0]))

    def test_snapshot_restored_mass_is_used_in_subsequent_stages(self):
        geometry = ThrustArray(
            self.tensor([[[1.0, 0.0, 0.0]]]), self.tensor([[[0.0, 1.0, 0.0]]])
        )
        component = ContinuousComponent(
            "force",
            0,
            lambda context: ComponentOutput(
                wrench=geometry.evaluate(
                    context.controls, context.mass_properties.cg_body
                )
            ),
        )
        model = CompositeDynamics([component], model_id="abstract-restored-cg-v1")
        state = model.layout.new_state(1, device=self.device, dtype=torch.float64)
        sim = self.simulation(model, state, dt=0.1, decimation=1)
        original = sim.state_dict()
        changed = MassProperties(
            self.tensor([1.0]),
            self.tensor([[0.0, 1.0, 0.0]]),
            torch.eye(3, device=self.device, dtype=torch.float64)[None],
        )
        sim.configure_mass(changed)
        sim.step(self.tensor([[1.0]]))
        self.close(sim.read_state().omega_body[:, 2], [0.0])
        sim.load_state_dict(original)
        sim.step(self.tensor([[1.0]]))
        self.close(sim.read_state().omega_body[:, 2], [-0.1])
