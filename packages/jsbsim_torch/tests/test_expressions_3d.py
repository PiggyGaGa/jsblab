"""TST-319: strict native-style 3D XML slices and generic runtime composition."""

import hashlib

import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig, Wrench
from jsbsim_torch.models import FunctionGraph, UnsupportedModelError
from jsbsim_torch.sim import ComponentOutput, CompositeDynamics, ContinuousComponent
from support import TensorTest

TABLE = """<table>
  <independentVar lookup="table">z</independentVar>
  <independentVar lookup="column">y</independentVar>
  <independentVar lookup="row">x</independentVar>
  <tableData breakPoint="0">0 4
    0 1 13
    2 5 17</tableData>
  <tableData breakPoint="3">0 4
    0 13 25
    2 17 149</tableData>
</table>"""


class Expression3DTests(TensorTest):
    def graph(self, table=TABLE, dtype=torch.float64):
        return FunctionGraph.from_xml(
            f'<functions><function name="map">{table}</function></functions>',
            device=self.device,
            dtype=dtype,
        )

    def test_reordered_lookup_declarations_and_known_trilinear_values(self):
        graph = self.graph()
        props = {
            "x": self.tensor([1.0, 2.0, -1.0]),
            "y": self.tensor([2.0, 4.0, 0.0]),
            "z": self.tensor([1.5, 3.0, 1.5]),
        }
        self.close(
            graph.evaluate(props, self.tensor([0.0] * 3))["map"], [30.0, 149.0, 7.0]
        )
        self.assertEqual(graph.required_properties, frozenset({"x", "y", "z"}))

    def test_signed_outer_property_and_forward_function_dependency(self):
        table = TABLE.replace(
            ">x</independentVar>", ">derived_x</independentVar>"
        ).replace(">z</independentVar>", ">-depth</independentVar>")
        xml = f"""<functions><function name="output"><product><value>2</value><property>map</property></product></function>
          <function name="map">{table}</function>
          <function name="derived_x"><sum><property>x</property><value>1</value></sum></function></functions>"""
        graph = FunctionGraph.from_xml(xml, device=self.device, dtype=torch.float64)
        result = graph.evaluate(
            {
                "x": self.tensor([0.0]),
                "y": self.tensor([2.0]),
                "depth": self.tensor([-1.5]),
            },
            self.tensor([0.0]),
        )
        self.close(result["map"], [30.0])
        self.close(result["output"], [60.0])
        self.assertEqual(graph.required_properties, frozenset({"x", "y", "depth"}))

    def test_different_slice_grids_keep_native_per_slice_clamping(self):
        table = """<table><independentVar lookup="row">x</independentVar>
          <independentVar lookup="column">y</independentVar><independentVar lookup="table">z</independentVar>
          <tableData breakPoint="0">0 4
             0 0 8
             2 2 10</tableData>
          <tableData breakPoint="1">2 6
             1 8 16
             2 9 17
             3 10 18</tableData></table>"""
        props = {
            "x": self.tensor([0.0, 2.0, -1.0]),
            "y": self.tensor([0.0, 3.0, 10.0]),
            "z": self.tensor([0.5] * 3),
        }
        self.close(
            self.graph(table).evaluate(props, self.tensor([0.0] * 3))["map"],
            [4.0, 9.5, 12.0],
        )

    def test_float32_graph_and_interior_property_gradients(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                props = {
                    name: self.tensor([value], dtype).requires_grad_()
                    for name, value in (("x", 1.0), ("y", 2.0), ("z", 1.5))
                }
                value = self.graph(dtype=dtype).evaluate(
                    props, self.tensor([0.0], dtype)
                )["map"]
                value.sum().backward()
                self.close(value, [30.0])
                for name, expected in (("x", 17.0), ("y", 10.5), ("z", 14.0)):
                    self.close(props[name].grad, [expected])

    def test_missing_misshaped_and_nonfinite_properties_keep_diagnostics(self):
        graph = self.graph()
        props = {
            "x": self.tensor([1.0, 1.0, 1.0, 1.0]),
            "y": self.tensor([2.0] * 4),
            "z": self.tensor([1.5, torch.nan, torch.inf, -torch.inf]),
        }
        result = graph.evaluate(props, self.tensor([0.0] * 4))["map"]
        self.close(result[:1], [30.0])
        self.assertTrue(bool(torch.isnan(result[1:]).all()))
        for name in ("x", "y", "z"):
            missing = dict(props)
            del missing[name]
            with self.subTest(missing=name), self.assertRaises(KeyError):
                graph.evaluate(missing, self.tensor([0.0] * 4))
            malformed = dict(props, **{name: self.tensor([0.0])})
            with self.subTest(shape=name), self.assertRaises(ValueError):
                graph.evaluate(malformed, self.tensor([0.0] * 4))

    def test_missing_duplicate_and_unsupported_lookup_axes_are_rejected(self):
        for table in (
            TABLE.replace('lookup="table"', 'lookup="column"'),
            TABLE.replace('lookup="table"', ""),
            TABLE.replace('lookup="table"', 'lookup="axis4"'),
            TABLE.replace(
                "</table>", '<independentVar lookup="axis4">w</independentVar></table>'
            ),
            TABLE.replace(">z</independentVar>", "></independentVar>"),
        ):
            with self.subTest(xml=table), self.assertRaises(ValueError):
                self.graph(table)

    def test_missing_nonfinite_and_nonincreasing_breakpoints_are_rejected(self):
        for table in (
            TABLE.replace(' breakPoint="0"', ""),
            TABLE.replace('breakPoint="0"', 'breakpoint="0"'),
            TABLE.replace('breakPoint="0"', 'breakPoint="nan"'),
            TABLE.replace('breakPoint="3"', 'breakPoint="inf"'),
            TABLE.replace('breakPoint="3"', 'breakPoint="0"'),
            TABLE.replace('breakPoint="3"', 'breakPoint="-1"'),
        ):
            with self.subTest(xml=table), self.assertRaises(ValueError):
                self.graph(table)

    def test_invalid_leaf_data_slice_count_and_nested_tables_are_rejected(self):
        for table in (
            TABLE.replace("0 13 25", "0 13"),
            TABLE.replace("2 17 149", "2 17 nan"),
            TABLE.replace("2 17 149", "0 17 149"),
            TABLE.replace("0 13 25\n    2 17 149", ""),
            TABLE[: TABLE.index('  <tableData breakPoint="3">')] + "</table>",
        ):
            with self.subTest(xml=table), self.assertRaises(ValueError):
                self.graph(table)
        for table in (
            TABLE.replace(
                '<tableData breakPoint="0">', '<tableData breakPoint="0" unknown="1">'
            ),
            TABLE.replace("0 1 13", '<tableData breakPoint="0">0 1</tableData>'),
            TABLE.replace("</table>", "<unknown/></table>"),
        ):
            with self.subTest(xml=table), self.assertRaises(UnsupportedModelError):
                self.graph(table)
        with self.assertRaisesRegex(ValueError, "3D slice 1"):
            self.graph(TABLE.replace("0 13 25", "0 13"))
        with self.assertRaisesRegex(UnsupportedModelError, "3D slice 0"):
            self.graph(
                TABLE.replace(
                    '<tableData breakPoint="0">',
                    '<tableData breakPoint="0" unknown="1">',
                )
            )

    def test_source_report_declares_dimensions_and_preserves_digest(self):
        xml = f'<functions><function name="map">{TABLE}</function></functions>'
        graph = FunctionGraph.from_xml(
            xml,
            device=self.device,
            dtype=torch.float64,
            source_license="Synthetic test data",
        )
        report = graph.report()
        self.assertEqual(
            report["sha256"], hashlib.sha256(xml.encode("utf-8")).hexdigest()
        )
        self.assertEqual(report["supported_table_dimensions"], [1, 2, 3])
        self.assertEqual(report["table_boundary"], "endpoint clamp")
        self.assertEqual(report["source_license"], "Synthetic test data")
        self.assertIn("no resampling", report["table_3d_grid"])

    def test_imported_map_drives_batch_runtime_reset_and_snapshot_replay(self):
        graph = self.graph()

        def loads(context):
            props = {
                name: context.controls[:, i] for i, name in enumerate(("x", "y", "z"))
            }
            force_x = graph.evaluate(props, context.time)["map"]
            force = torch.stack(
                (force_x, torch.zeros_like(force_x), torch.zeros_like(force_x)), -1
            )
            return ComponentOutput(wrench=Wrench(force, torch.zeros_like(force)))

        model = CompositeDynamics(
            [ContinuousComponent("loads", 0, loads)],
            model_id=f"synthetic-3d-map/{graph.report()['sha256']}",
        )
        initial = model.layout.new_state(2, device=self.device, dtype=torch.float64)
        props = MassProperties(
            self.tensor([1.0, 2.0]),
            self.tensor([[0.0, 0.0, 0.0]] * 2),
            torch.eye(3, device=self.device, dtype=torch.float64).expand(2, 3, 3),
        )
        sim = Simulation(
            initial,
            props,
            model=model,
            model_id=model.model_id,
            config=SimulationConfig(0.01, 10),
            gravity_ned=torch.zeros_like(initial.position_ned),
        )
        controls = self.tensor([[1.0, 2.0, 1.5], [2.0, 4.0, 3.0]])
        for _ in range(10):
            sim.step(controls)
        self.close(sim.read_state().position_ned[:, 0], [15.0, 37.25])
        self.close(sim.read_state().velocity_body[:, 0], [30.0, 74.5])
        saved = sim.state_dict()
        sim.step(controls)
        expected = sim.read_state().data
        sim.load_state_dict(saved)
        sim.step(controls)
        self.close(sim.read_state().data, expected)
        healthy = sim.read_state().data[:1].clone()
        sim.reset([1])
        self.close(sim.read_state().data[:1], healthy)
        self.close(sim.read_state().data[1:], initial.data[1:])
