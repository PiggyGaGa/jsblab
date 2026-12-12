"""TST-338: strict fuel schema, signals, gross loads, initialization and replay."""

import copy

import torch

from jsbsim_torch import FlightState, SimulationConfig
from jsbsim_torch.models import build_simulation
from generic_fixtures import force_spec
from support import TensorTest


class FuelAssemblyTests(TensorTest):
    def spec(self):
        spec = force_spec()
        spec["controls"] = {"burn": 2, "force": 1}
        spec["parameters"] = {}
        spec["mass"] = {"mass": 2., "cg": [0., 0., 0.], "inertia": [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]],
                        "inertia_convention": "carrier"}
        spec["components"] = [{"kind": "point_loads", "name": "load", "axes": [[0., 0., 1.]],
                               "points": [[0., 0., 0.]], "thrust": "control/force"}]
        spec["fuel"] = {"name": "tanks", "flow_model": "co-moving-removal", "capacity": [4., 4.],
                        "unusable": [.1, .1], "locations": [[2., 0., 0.], [-2., 0., 0.]],
                        "specific_inertia": [[[0., 0., 0.]]*3]*2, "initial": [1., 2.], "demand": "control/burn"}
        return spec

    def build(self, spec=None, n=1, dtype=torch.float64, **kwargs):
        return build_simulation(self.spec() if spec is None else spec, n, device=self.device, dtype=dtype,
                                config=SimulationConfig(.01), **kwargs)

    def test_initial_contents_dry_vs_gross_mass_and_force_uses_gross_cg(self):
        runtime = self.build()
        self.close(runtime.simulation.base_mass_properties().mass, [2.])
        self.close(runtime.simulation.mass_properties().mass, [5.])
        self.close(runtime.simulation.mass_properties().cg_body, [[-.4, 0., 0.]])
        self.close(runtime.model.layout.view(runtime.simulation.read_state().systems, "tanks"), [[1., 2., 0., 0.]])
        output = runtime.model.evaluate_with_mass_properties(runtime.simulation.read_state(), self.tensor([[0., 0., 3.]]),
            runtime.simulation.time, runtime.simulation.mass_properties())
        self.close(output.wrench.force_body, [[0., 0., 3.]])
        self.close(output.wrench.moment_body, [[0., -1.2, 0.]])

    def test_per_environment_fuel_and_derived_environment_velocity(self):
        spec = self.spec()
        spec["fuel"]["initial"] = [[1., 2.], [2., 1.]]
        runtime = self.build(spec, n=2)
        self.close(runtime.simulation.mass_properties().cg_body[:, 0], [-.4, .4])
        runtime.step(self.tensor([[.5, 1., 0.], [1., .5, 0.]]))
        self.close(runtime.simulation.mass_properties().mass, [4.985, 4.985])
        sample = runtime.sample_environment()
        self.close(sample.cg_position_velocity_ned-sample.ground_velocity_ned, runtime.simulation.read_mass_sample().cg_dot)
        self.close(runtime.simulation.fault_codes, [0, 0], atol=0, rtol=0)

    def test_fuel_and_mass_signals_bind_through_existing_function_graph(self):
        spec = self.spec()
        spec["functions"] = {"xml": '<functions><function name="load"><property>gross</property></function></functions>',
                             "bindings": {"gross": "mass/mass"}}
        spec["components"] = [
            {"kind": "point_loads", "name": "fuel_load", "axes": [[0., 0., 1.]]*2,
             "points": [[0., 0., 0.]]*2, "thrust": "fuel/contents"},
            {"kind": "point_loads", "name": "gross_load", "axes": [[0., 0., 1.]],
             "points": [[0., 0., 0.]], "thrust": "function/load"},
        ]
        runtime = self.build(spec)
        output = runtime.model.evaluate_with_mass_properties(runtime.simulation.read_state(), self.tensor([[0., 0., 0.]]),
            runtime.simulation.time, runtime.simulation.mass_properties())
        self.close(output.wrench.force_body, [[0., 0., 8.]])
        self.close(output.wrench.moment_body, [[0., -3.2, 0.]])

    def test_configured_checkpoint_partial_reset_and_identity(self):
        runtime = self.build(n=2)
        controls = self.tensor([[.5, .2, 0.], [.2, .5, 0.]])
        runtime.step(controls)
        checkpoint = runtime.state_dict()
        runtime.step(controls)
        expected = runtime.simulation.read_state().data
        runtime.load_state_dict(checkpoint)
        runtime.step(controls)
        self.close(runtime.simulation.read_state().data, expected, atol=0, rtol=0)
        runtime.reset([1])
        self.close(runtime.simulation.read_state().data[:1], expected[:1], atol=0, rtol=0)
        self.close(runtime.model.layout.view(runtime.simulation.read_state().systems, "tanks")[1:], [[1., 2., 0., 0.]])
        different = self.spec()
        different["fuel"]["capacity"] = [5., 4.]
        with self.assertRaises(ValueError):
            self.build(different, n=2).load_state_dict(checkpoint)

    def test_explicit_initial_state_overrides_declared_default_and_is_validated(self):
        initial = FlightState.zeros(1, num_systems=4, device=self.device, dtype=torch.float64)
        initial.systems[:] = self.tensor([[.5, .5, 0., 0.]])
        runtime = self.build(initial_state=initial)
        self.close(runtime.simulation.mass_properties().mass, [3.])
        self.close(runtime.simulation.mass_properties().cg_body, [[0., 0., 0.]])
        initial.systems[0, 0] = -1.
        with self.assertRaises(ValueError):
            self.build(initial_state=initial)

    def test_strict_schema_and_signal_widths_reject_unsupported_fuel_models(self):
        original = self.spec()
        candidates = []
        bad = copy.deepcopy(original)
        bad["fuel"]["flow_model"] = "arbitrary-flow"
        candidates.append(bad)
        bad = copy.deepcopy(original)
        del bad["fuel"]["flow_model"]
        candidates.append(bad)
        for key, value in (("initial", [5., 2.]), ("demand", "control/force"),
                           ("name", "load"), ("inflow", 1.), ("locations", [])):
            bad = copy.deepcopy(original)
            bad["fuel"][key] = value
            candidates.append(bad)
        for bad in candidates:
            with self.subTest(config=bad), self.assertRaises(ValueError):
                self.build(bad)

    def test_float32_batch_single_and_owned_mass_sample(self):
        runtime = self.build(n=2, dtype=torch.float32)
        single = self.build(dtype=torch.float32)
        controls = self.tensor([[.1, .2, 0.]]*2, torch.float32)
        runtime.step(controls)
        single.step(controls[:1])
        self.close(runtime.simulation.read_state().data[:1], single.simulation.read_state().data, atol=2e-6, rtol=1e-6)
        self.close(runtime.simulation.mass_properties().mass, [4.997]*2, atol=2e-6, rtol=1e-6)
        runtime.simulation.read_mass_sample().cg_body.zero_()
        self.assertGreater(float(runtime.simulation.read_mass_sample().cg_body.abs().sum()), 0.)
