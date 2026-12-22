"""TST-306: generic XML functions, strict rejection and dependency ordering."""

import hashlib
import tempfile
from pathlib import Path

import torch
from jsbsim_torch.models import FunctionGraph, UnsupportedModelError
from support import TensorTest


class ExpressionTests(TensorTest):
    def graph(self, text):
        return FunctionGraph.from_xml(text, device=self.device, dtype=torch.float64)

    def test_forward_reference_and_signed_property(self):
        graph = self.graph("""<functions>
          <function name="out"><sum><property>gain</property><property>-bias</property></sum></function>
          <function name="gain"><product><value>2</value><property>x</property></product></function>
        </functions>""")
        prototype = self.tensor([0.0, 0.0])
        inputs = {"x": self.tensor([3.0, 4.0]), "bias": self.tensor([1.0, 2.0])}
        result = graph.evaluate(inputs, prototype)
        self.close(result["out"], [5.0, 6.0])
        self.assertEqual(graph.required_properties, frozenset({"x", "bias"}))
        self.assertNotIn("out", inputs)

    def test_one_and_two_dimensional_tables(self):
        graph = self.graph("""<functions>
          <function name="a"><table><independentVar>x</independentVar>
            <tableData>0 1
                       2 5</tableData></table></function>
          <function name="b"><table>
            <independentVar lookup="column">y</independentVar>
            <independentVar lookup="row">x</independentVar>
            <tableData>0 3
                       0 1 10
                       2 5 20</tableData></table></function>
        </functions>""")
        values = graph.evaluate(
            {"x": self.tensor([1.0, 4.0]), "y": self.tensor([1.5, -1.0])},
            self.tensor([0.0, 0.0]),
        )
        self.close(values["a"], [3.0, 5.0])
        self.close(values["b"], [9.0, 5.0])

    def test_domain_failures_preserve_nonfinite_diagnostics(self):
        graph = self.graph("""<functions>
          <function name="ratio"><quotient><value>0</value><property>x</property></quotient></function>
          <function name="root"><sqrt><property>x</property></sqrt></function>
        </functions>""")
        result = graph.evaluate(
            {"x": self.tensor([0.0, -1.0])}, self.tensor([0.0, 0.0])
        )
        self.assertTrue(bool(torch.isposinf(result["ratio"][0])))
        self.assertTrue(bool(torch.isneginf(result["root"][1])))

    def test_grouped_lookup_matches_independent_grids(self):
        """PRF-002, TST-431. Compare each packed result with its single-table graph."""
        expressions = {
            "one": """<table><independentVar>-x</independentVar>
                <tableData>-2 4
                           0 2
                           3 -1</tableData></table>""",
            "constant": """<table><independentVar>x</independentVar>
                <tableData>5 8</tableData></table>""",
            "surface": """<product><property>y</property><table>
                <independentVar lookup="column">y</independentVar>
                <independentVar lookup="row">x</independentVar>
                <tableData>0 3
                           0 1 10
                           2 5 20</tableData></table></product>""",
            "line": """<table><independentVar lookup="row">y</independentVar>
                <independentVar lookup="column">-x</independentVar>
                <tableData>-2 0 3
                           1 -1 3 2</tableData></table>""",
            "column": """<table><independentVar lookup="row">x</independentVar>
                <independentVar lookup="column">y</independentVar>
                <tableData>0
                           0 1
                           1 2
                           2 6</tableData></table>""",
        }
        functions = {
            key: f'<function name="{key}">{xml}</function>'
            for key, xml in expressions.items()
        }
        for dtype in (torch.float32, torch.float64):

            def graph(body, dtype=dtype):
                return FunctionGraph.from_xml(
                    f"<functions>{body}</functions>", device=self.device, dtype=dtype
                )

            combined = graph("".join(functions.values()))
            single = {name: graph(body) for name, body in functions.items()}
            x = self.tensor([-6, 0, 0.5, 1, 2, 8, torch.nan, torch.inf, 1], dtype)
            y = self.tensor([4, 1, 1.5, 3, 0, -1, 0, 2, -torch.inf], dtype)
            for queries in ({"x": x, "y": y}, {"x": y[:3], "y": x[:3]}):
                prototype = queries["x"]
                result = combined.evaluate(queries, prototype)
                for name, reference in single.items():
                    torch.testing.assert_close(
                        result[name],
                        reference.evaluate(queries, prototype)[name],
                        equal_nan=True,
                        rtol=0,
                        atol=0,
                    )
            x = self.tensor([0.5], dtype).requires_grad_()
            y = self.tensor([1.5], dtype).requires_grad_()
            inputs = {"x": x, "y": y}
            packed = sum(combined.evaluate(inputs, x).values())
            separate = sum(g.evaluate(inputs, x)[k] for k, g in single.items())
            torch.testing.assert_close(
                torch.autograd.grad(packed.sum(), (x, y)),
                torch.autograd.grad(separate.sum(), (x, y)),
            )

    def test_dependent_table_reads_current_named_value_and_preserves_inputs(self):
        graph = self.graph("""<functions>
            <function name="result"><table><independentVar>copy</independentVar>
                <tableData>0 0
                           2 4</tableData></table></function>
            <function name="copy"><sum><property>x</property></sum></function>
            <function name="a"><table><independentVar>x</independentVar>
                <tableData>0 1</tableData></table></function>
            <function name="b"><table><independentVar>x</independentVar>
                <tableData>0 2</tableData></table></function>
        </functions>""")
        original = self.tensor([0.5, 1.5])
        outputs = graph.evaluate({"x": original, "copy": -original}, original)
        self.close(outputs["result"], [1.0, 3.0])
        outputs["copy"].zero_()
        self.close(original, [0.5, 1.5])

    def test_unknown_fields_cycles_and_full_aircraft_are_rejected(self):
        for text in (
            '<functions><function name="a"><unrecognized><value>1</value></unrecognized></function></functions>',
            '<functions><function name="a" type="post"><value>1</value></function></functions>',
            '<fdm_config name="arbitrary"/>',
            '<functions><function name="a"><property>b</property></function><function name="b"><property>a</property></function></functions>',
            '<functions><function name="a"><value>1</value></function><function name="a"><value>2</value></function></functions>',
        ):
            with self.subTest(xml=text), self.assertRaises(ValueError):
                self.graph(text)

    def test_missing_or_misshaped_properties_are_not_zero(self):
        graph = self.graph(
            '<functions><function name="a"><property>x</property></function></functions>'
        )
        with self.assertRaises(KeyError):
            graph.evaluate({}, self.tensor([0.0]))
        with self.assertRaises(ValueError):
            graph.evaluate({"x": self.tensor(3.0)}, self.tensor([0.0]))
        with self.assertRaises(UnsupportedModelError):
            self.graph(
                '<functions><function name="a"><table type="internal"/></function></functions>'
            )
        with self.assertRaises(UnsupportedModelError):
            self.graph("""<functions><function name="a"><table><independentVar>x</independentVar>
                <tableData>0 1<unrecognized/></tableData></table></function></functions>""")

    def test_file_source_report_preserves_raw_byte_digest_and_attribution(self):
        source = b'<functions>\r\n<function name="a"><value>2</value></function>\r\n</functions>'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "functions.xml"
            path.write_bytes(source)
            graph = FunctionGraph.from_file(
                path,
                device=self.device,
                dtype=torch.float64,
                source_license="Synthetic test data",
            )
            report = graph.report()
            self.assertEqual(report["sha256"], hashlib.sha256(source).hexdigest())
            self.assertEqual(report["source_path"], str(path.resolve()))
            self.assertEqual(report["source_license"], "Synthetic test data")
            self.close(graph.evaluate({}, self.tensor([0.0]))["a"], [2.0])
