"""TST-327: strict generic assembly, analytical integration and checkpoints."""

import copy
import math
import tempfile
from pathlib import Path

import torch
from generic_fixtures import force_spec
from jsbsim_torch import SimulationConfig
from jsbsim_torch.models import build_simulation, simulation_from_file
from support import TensorTest


class ModelAssemblyTests(TensorTest):
    def build(
        self, spec=None, n=2, *, dt=0.01, decimation=1, dtype=torch.float64, **kwargs
    ):
        return build_simulation(
            force_spec() if spec is None else spec,
            n,
            device=self.device,
            dtype=dtype,
            config=SimulationConfig(dt, decimation),
            **kwargs,
        )

    def test_actuator_load_mass_and_rk_coupling_match_closed_form(self):
        spec = force_spec()
        spec["mass"]["mass"] = [1.0, 2.0]
        runtime = self.build(spec, dt=0.005, decimation=10)
        for _ in range(20):
            runtime.step(self.tensor([[1.0], [1.0]]))
        state = runtime.simulation.read_state()
        decay = math.exp(-5)
        position, velocity = 0.5 - 0.2 + 0.04 * (1 - decay), 1 - 0.2 * (1 - decay)
        self.close(state.position_ned[:, 0], [position, position / 2], atol=2e-9)
        self.close(state.velocity_body[:, 0], [velocity, velocity / 2], atol=2e-9)
        self.close(
            runtime.model.layout.view(state.systems, "force_state"),
            [[1 - decay]] * 2,
            atol=2e-9,
        )
        self.close(runtime.simulation.fault_codes, [0, 0], atol=0, rtol=0)

    def test_filter_pid_delay_hold_and_same_tick_connections(self):
        spec = force_spec()
        spec["components"] = [
            {
                "kind": "filter",
                "name": "filter",
                "a": [[-1.0]],
                "b": [[1.0]],
                "c": [[1.0]],
                "d": [[0.0]],
                "input": "control/force",
                "period_steps": 2,
            },
            {
                "kind": "pid",
                "name": "pid",
                "width": 1,
                "kp": [1.0],
                "ki": [0.0],
                "kd": [0.0],
                "derivative_tau": [0.0],
                "lower": [-10.0],
                "upper": [10.0],
                "error": "control/force",
            },
            {
                "kind": "delay",
                "name": "delay",
                "width": 1,
                "delay_steps": 1,
                "input": "output/pid",
            },
        ]
        runtime = self.build(spec, n=1, dt=0.1)
        for _ in range(3):
            runtime.step(self.tensor([[1.0]]))
        state = runtime.simulation.read_state()
        self.close(
            runtime.model.layout.view(state.systems, "filter"),
            [[1 - math.exp(-0.4), 1 - math.exp(-0.2)]],
        )
        self.close(runtime.model.layout.view(state.systems, "pid")[:, -1:], [[1.0]])
        self.close(runtime.model.layout.view(state.systems, "delay"), [[1.0, 1.0]])

    def test_expression_bound_aerodynamics_uses_stage_air_data(self):
        spec = force_spec()
        spec["controls"] = {}
        spec["functions"] = {
            "xml": """<functions>
          <function name="zero"><value>0</value></function>
          <function name="lift"><value>1</value></function></functions>""",
            "bindings": {},
        }
        spec["components"] = [
            {
                "kind": "aerodynamics",
                "name": "aero",
                "area": 1.0,
                "lengths": [1.0] * 3,
                "reference_point": [0.0] * 3,
                "force_coefficients": [
                    "function/zero",
                    "function/zero",
                    "function/lift",
                ],
                "moment_coefficients": ["function/zero"] * 3,
            }
        ]
        runtime = self.build(spec, n=1, dt=0.001)
        initial = runtime.simulation.read_state()
        initial.velocity_body[:, 0] = 10.0
        runtime.reset(state=initial, advance_random=False)
        flight = runtime.sample_environment()
        output = runtime.model.evaluate_with_mass_properties(
            initial,
            self.tensor([[]]),
            runtime.simulation.time,
            runtime.simulation.mass_properties(),
        )
        expected = self.tensor([[0.0, 0.0, -50 * float(flight.atmosphere.density[0])]])
        self.close(output.wrench.force_body, expected)
        self.close(output.wrench.moment_body, [[0.0, 0.0, 0.0]])
        runtime.step()
        self.close(runtime.simulation.fault_codes, [0], atol=0, rtol=0)

    def test_dynamic_propeller_factory_carrier_conversion_and_torque_response(self):
        spec = force_spec()
        spec["mass"]["inertia"] = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
        spec["components"] = [
            {
                "kind": "dynamic_propeller",
                "name": "shaft",
                "diameter": 1.0,
                "axis": [1.0, 0.0, 0.0],
                "location": [0.0] * 3,
                "spin": [1.0, -1.0],
                "inertia": 1.0,
                "ct": {"rows": [0.0], "values": [0.0]},
                "cp": {"rows": [0.0], "values": [0.0]},
                "stall_torque": 2.0,
                "no_load_speed": 100.0,
                "command": "control/force",
            }
        ]
        runtime = self.build(spec, dt=0.005)
        self.close(
            runtime.simulation.mass_properties().inertia,
            2 * torch.eye(3, device=self.device, dtype=torch.float64).expand(2, 3, 3),
        )
        for _ in range(20):
            runtime.step(self.tensor([[1.0], [1.0]]))
        state = runtime.simulation.read_state()
        nu = runtime.model.layout.view(state.systems, "shaft")[:, 0]
        expected = (200 / 3) * (1 - math.exp(-0.003))
        self.close(nu, [expected, -expected], atol=3e-9)
        self.close(state.omega_body[:, 0], [-expected / 2, expected / 2], atol=3e-9)
        self.close(2 * state.omega_body[:, 0] + nu, [0.0, 0.0], atol=3e-9)
        self.close(runtime.simulation.fault_codes, [0, 0], atol=0, rtol=0)

    def test_gaussian_wind_initial_phase_elapsed_time_and_pure_refresh(self):
        spec = force_spec(wind=True)
        spec["components"] = [spec["components"][-1]]
        spec["components"][0]["phase_steps"] = 1
        runtime = self.build(spec, n=1, dt=0.1)
        runtime.step()
        self.close(runtime.simulation.read_state().systems, [[0.0, 0.0, 0.0]])
        runtime.step()
        ticks = torch.tensor([1], device=self.device, dtype=torch.long)
        noise = runtime.random.normal(
            ticks, 3, stream=9, episode=runtime.episodes, dtype=torch.float64
        )
        expected = 3 * math.sqrt(1 - math.exp(-0.1)) * noise
        self.close(runtime.simulation.read_state().systems, expected)
        before = runtime.simulation.state_dict()
        runtime.sample_environment()
        runtime.sample_environment()
        self.close(
            runtime.simulation.read_state().data, before["state"], atol=0, rtol=0
        )
        runtime.step()
        runtime.step()
        self.close(runtime.simulation.read_state().systems, expected)
        runtime.step()
        noise = runtime.random.normal(
            torch.tensor([4], device=self.device),
            3,
            stream=9,
            episode=runtime.episodes,
            dtype=torch.float64,
        )
        self.close(
            runtime.simulation.read_state().systems,
            math.exp(-0.15) * expected + 3 * math.sqrt(1 - math.exp(-0.3)) * noise,
        )

    def test_partial_episode_reset_repeat_and_healthy_row_isolation(self):
        runtime = self.build(force_spec(wind=True))
        for _ in range(4):
            runtime.step(self.tensor([[1.0], [1.0]]))
        before = runtime.simulation.read_state().data[:1].clone()
        runtime.reset([1])
        self.close(runtime.episodes, [0, 1], atol=0, rtol=0)
        self.close(runtime.simulation.read_state().data[:1], before, atol=0, rtol=0)
        for _ in range(4):
            runtime.step(self.tensor([[1.0], [1.0]]))
        first = runtime.model.layout.view(
            runtime.simulation.read_state().systems, "gust"
        )[1:].clone()
        runtime.reset([1], advance_random=False)
        for _ in range(4):
            runtime.step(self.tensor([[1.0], [1.0]]))
        self.close(
            runtime.model.layout.view(runtime.simulation.read_state().systems, "gust")[
                1:
            ],
            first,
            atol=0,
            rtol=0,
        )
        runtime.reset([1])
        for _ in range(4):
            runtime.step(self.tensor([[1.0], [1.0]]))
        self.assertFalse(
            torch.equal(
                runtime.model.layout.view(
                    runtime.simulation.read_state().systems, "gust"
                )[1:],
                first,
            )
        )

    def test_combined_checkpoint_restores_parameters_episodes_and_replay(self):
        runtime = self.build(force_spec(wind=True))
        controls = self.tensor([[1.0], [1.0]])
        for _ in range(4):
            runtime.step(controls)
        saved = runtime.state_dict()
        runtime.step(controls)
        expected = runtime.simulation.read_state().data
        runtime.reset([1])
        runtime.configure_parameters({"tau": self.tensor([[0.4]])}, [1])
        runtime.step(controls)
        runtime.load_state_dict(saved)
        self.close(runtime.parameters.views["tau"], [[0.2], [0.2]])
        self.close(runtime.episodes, [0, 0], atol=0, rtol=0)
        runtime.step(controls)
        self.close(runtime.simulation.read_state().data, expected)

    def test_invalid_checkpoint_fields_reject_without_partial_mutation(self):
        runtime = self.build(force_spec(wind=True))
        runtime.step(self.tensor([[1.0], [1.0]]))
        before = runtime.state_dict()
        candidates = []
        bad = copy.deepcopy(before)
        bad["parameters"]["tau"][0] = 0.0
        candidates.append(bad)
        bad = copy.deepcopy(before)
        bad["episodes"][0] = -1
        candidates.append(bad)
        bad = copy.deepcopy(before)
        bad["simulation"]["state"][0, 6:10] = 0.0
        candidates.append(bad)
        for bad in candidates:
            with self.subTest(record=bad), self.assertRaises(ValueError):
                runtime.load_state_dict(bad)
            self.close(
                runtime.simulation.read_state().data,
                before["simulation"]["state"],
                atol=0,
                rtol=0,
            )
            self.close(
                runtime.parameters.views["tau"],
                before["parameters"]["tau"],
                atol=0,
                rtol=0,
            )
            self.close(runtime.episodes, before["episodes"], atol=0, rtol=0)

    def test_parameter_boundary_and_independent_runtime_instances(self):
        first, second = self.build(), self.build()
        first.configure_parameters({"tau": self.tensor([[0.5]])}, [0])
        self.close(second.parameters.views["tau"], [[0.2], [0.2]])
        first.step(self.tensor([[1.0], [1.0]]))
        with self.assertRaises(ValueError):
            first.configure_parameters({"tau": self.tensor([[0.7]])}, [0])
        first.reset([0])
        first.configure_parameters({"tau": self.tensor([[0.7]])}, [0])
        self.close(second.episodes, [0, 0], atol=0, rtol=0)
        self.close(second.simulation.physics_steps, [0, 0], atol=0, rtol=0)

    def test_external_function_bindings_read_live_scalar_parameters(self):
        spec = force_spec()
        spec["parameters"]["gain"] = {"shape": [], "value": 2.0}
        spec["functions"] = {
            "xml": '<functions><function name="scaled"><product><property>u</property><property>g</property></product></function></functions>',
            "bindings": {"u": "control/force", "g": "parameter/gain"},
        }
        spec["components"][0]["command"] = "function/scaled"
        runtime = self.build(spec, dt=0.0025, decimation=4)
        command = self.tensor([[1.0], [1.0]])
        runtime.step(command)
        self.close(
            runtime.model.layout.view(
                runtime.simulation.read_state().systems, "force_state"
            ),
            [[2 * (1 - math.exp(-0.05))]] * 2,
            atol=2e-9,
        )
        runtime.reset([1])
        runtime.configure_parameters({"gain": self.tensor([0.5])}, [1])
        runtime.step(command)
        self.close(
            runtime.model.layout.view(
                runtime.simulation.read_state().systems, "force_state"
            ),
            [[2 * (1 - math.exp(-0.1))], [0.5 * (1 - math.exp(-0.05))]],
            atol=2e-9,
        )

    def test_unknown_fields_bad_signal_widths_and_identity_mismatches(self):
        candidates = []
        for path, value in (("units", "imperial"), ("unknown", 1)):
            spec = force_spec()
            spec[path] = value
            candidates.append(spec)
        spec = force_spec()
        spec["components"][0]["command"] = "control/missing"
        candidates.append(spec)
        spec = force_spec()
        spec["components"][0]["unexpected"] = 1
        candidates.append(spec)
        spec = force_spec()
        spec["identities"] = [1, 1]
        candidates.append(spec)
        spec = force_spec()
        spec["mass"]["inertia_convention"] = "unspecified"
        candidates.append(spec)
        spec = force_spec()
        spec["components"][1]["thrust"] = ["state/velocity_body"]
        candidates.append(spec)
        for spec in candidates:
            with self.subTest(spec=spec), self.assertRaises((ValueError, KeyError)):
                self.build(spec)
        a = force_spec()
        a["controls"] = {"force": 1, "unused": 1}
        b = copy.deepcopy(a)
        b["controls"] = {"unused": 1, "force": 1}
        first, second = self.build(a), self.build(b)
        self.assertNotEqual(first.model.model_id, second.model.model_id)
        with self.assertRaises(ValueError):
            second.load_state_dict(first.state_dict())

    def test_json_example_and_duplicate_field_rejection(self):
        path = Path(__file__).resolve().parents[3] / "docs/examples/generic-model.json"
        runtime = simulation_from_file(path, 2, device=self.device, dtype=torch.float64)
        runtime.step(self.tensor([[1.0], [1.0]]))
        self.close(runtime.simulation.fault_codes, [0, 0], atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "duplicate.json"
            bad.write_text('{"format":"a","format":"b"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                simulation_from_file(bad, 2, device=self.device)

    def test_float32_configuration_and_analytical_actuator(self):
        runtime = self.build(n=1, dt=0.01, decimation=10, dtype=torch.float32)
        runtime.step(self.tensor([[1.0]], torch.float32))
        state = runtime.simulation.read_state()
        self.close(
            runtime.model.layout.view(state.systems, "force_state"),
            [[1 - math.exp(-0.5)]],
            atol=3e-6,
            rtol=3e-6,
        )
