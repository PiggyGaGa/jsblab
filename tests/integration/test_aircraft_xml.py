"""TST-347/348/350/351/395: editable aircraft XML, SI parameters and propeller loads."""

import math
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import torch
from jsblab.asset_zoo import list_aircraft, load_aircraft, load_c172p_xml
from jsbsim_torch.dynamics.shaft import DynamicPropeller
from jsbsim_torch.models import (
    UnsupportedModelError,
    load_aircraft_xml,
    read_aircraft_parameters,
    read_fixed_pitch_propellers,
)


class AircraftXmlTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.entry = self.root / "aircraft/test/test.xml"
        self.entry.parent.mkdir(parents=True)
        (self.root / "engine").mkdir()

    def test_uses_aircraft_engine_directory_and_reuses_shared_documents(self):
        self.entry.write_text(
            "<fdm_config><propulsion>"
            '<engine file="motor"><thruster file="prop.xml"/></engine>'
            '<engine file="motor"><thruster file="prop.xml"/></engine>'
            "</propulsion></fdm_config>",
            encoding="utf-8",
        )
        local_engines = self.entry.parent / "Engines"
        local_engines.mkdir()
        (local_engines / "motor.xml").write_text("<piston_engine/>", encoding="utf-8")
        (self.root / "engine/motor.xml").write_text(
            "<electric_engine/>", encoding="utf-8"
        )
        (self.root / "engine/prop.xml").write_text("<propeller/>", encoding="utf-8")

        model = load_aircraft_xml("aircraft/test/test.xml", asset_root=self.root)
        engines = model.aircraft.root.findall("propulsion/engine")
        thrusters = model.aircraft.root.findall("propulsion/engine/thruster")
        self.assertIs(model.references[engines[0]], model.references[engines[1]])
        self.assertIs(model.references[thrusters[0]], model.references[thrusters[1]])
        self.assertEqual(model.references[engines[0]].root.tag, "piston_engine")
        self.assertEqual(model.references[thrusters[0]].root.tag, "propeller")

    def test_missing_and_outside_root_references_raise(self):
        for name, error in (("missing", FileNotFoundError), ("../outside", ValueError)):
            with self.subTest(name=name):
                self.entry.write_text(
                    f'<fdm_config><propulsion><engine file="{name}"/></propulsion></fdm_config>',
                    encoding="utf-8",
                )
                with self.assertRaises(error):
                    load_aircraft_xml(self.entry, asset_root=self.root)

    def test_unsupported_includes_and_invalid_airframe_raise(self):
        examples = (
            (
                '<fdm_config><aerodynamics file="aero"/></fdm_config>',
                UnsupportedModelError,
            ),
            ("<propeller/>", ValueError),
            ("<fdm_config>", ValueError),
        )
        for xml, error in examples:
            with self.subTest(xml=xml):
                self.entry.write_text(xml, encoding="utf-8")
                with self.assertRaises(error):
                    load_aircraft_xml(self.entry, asset_root=self.root)

    def test_external_documents_reject_nested_file_references(self):
        self.entry.write_text(
            '<fdm_config><propulsion><engine file="motor"/></propulsion></fdm_config>',
            encoding="utf-8",
        )
        (self.root / "engine/motor.xml").write_text(
            '<piston_engine file="other"/>', encoding="utf-8"
        )
        with self.assertRaisesRegex(UnsupportedModelError, "Nested XML references"):
            load_aircraft_xml(self.entry, asset_root=self.root)


class C172pAssetTests(unittest.TestCase):
    def setUp(self):
        self.asset_root = Path(__file__).resolve().parents[2] / "thirdparty/jsbsim"

    @staticmethod
    def copy_c172p(source, target):
        for path in (
            "aircraft/c172p/c172p.xml",
            "engine/eng_io320.xml",
            "engine/prop_75in2f.xml",
        ):
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source / path, destination)

    def test_reads_the_baseline_airframe_engine_and_thruster(self):
        model = load_c172p_xml(self.asset_root)
        self.assertEqual(model.aircraft.root.get("name"), "c172")
        sources = {
            document.path.name: document.root.tag
            for document in model.references.values()
        }
        self.assertEqual(
            sources, {"eng_io320.xml": "piston_engine", "prop_75in2f.xml": "propeller"}
        )

    def test_catalog_loads_edited_xml_without_a_checksum_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.copy_c172p(self.asset_root, root)
            original = load_c172p_xml(root)
            propeller = root / "engine/prop_75in2f.xml"
            document = ET.parse(propeller)
            diameter = document.getroot().find("diameter")
            assert diameter is not None and diameter.text is not None
            original_diameter = float(diameter.text)
            diameter.text = str(original_diameter + 1)
            document.write(propeller, encoding="utf-8", xml_declaration=True)
            with (root / "aircraft/c172p/c172p.xml").open("ab") as file:
                file.write(b"\n")
            modified = load_c172p_xml(root)
            original_prop = next(
                doc
                for doc in original.references.values()
                if doc.root.tag == "propeller"
            )
            modified_prop = next(
                doc
                for doc in modified.references.values()
                if doc.root.tag == "propeller"
            )
            self.assertEqual(
                float(modified_prop.root.findtext("diameter")), original_diameter + 1
            )
            self.assertNotEqual(original_prop.sha256, modified_prop.sha256)
            self.assertNotEqual(original.aircraft.sha256, modified.aircraft.sha256)

    def test_catalog_resolves_an_edited_aircraft_local_engine_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.copy_c172p(self.asset_root, root)
            local_engine = root / "aircraft/c172p/engine/custom_engine.xml"
            local_engine.parent.mkdir()
            copyfile(root / "engine/eng_io320.xml", local_engine)
            airframe = root / "aircraft/c172p/c172p.xml"
            document = ET.parse(airframe)
            engine = document.getroot().find("propulsion/engine")
            assert engine is not None
            engine.set("file", "custom_engine")
            document.write(airframe, encoding="utf-8", xml_declaration=True)
            model = load_aircraft("c172p", asset_root=root)
            engine = model.aircraft.root.find("propulsion/engine")
            self.assertEqual(model.references[engine].path, local_engine.resolve())
            self.assertEqual(model.references[engine].root.tag, "piston_engine")


class AircraftCatalogTests(unittest.TestCase):
    def test_registered_aircraft_share_loader_and_select_their_own_xml(self):
        cases = {
            "c172p": {"eng_io320.xml", "prop_75in2f.xml"},
            "c172r": {"engIO360C.xml", "prop_Clark_Y7570.xml"},
        }
        self.assertLessEqual(set(cases), set(list_aircraft()))
        for aircraft, expected in cases.items():
            with self.subTest(aircraft=aircraft):
                model = load_aircraft(aircraft)
                self.assertEqual(model.aircraft.path.name, f"{aircraft}.xml")
                self.assertEqual(
                    {doc.path.name for doc in model.references.values()}, expected
                )

    def test_unknown_aircraft_reports_registered_ids(self):
        with self.assertRaisesRegex(
            ValueError, "Unknown aircraft 'missing'.*c172p.*c172r"
        ):
            load_aircraft("missing")


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class AircraftParameterTests(unittest.TestCase):
    def read(self, *, point="", products="", convention="", tanks=""):
        xml = f"""<fdm_config>
          <metrics>
            <wingarea unit="FT2">10</wingarea><wingspan unit="FT">4</wingspan>
            <chord unit="FT">2</chord><wing_incidence unit="DEG">90</wing_incidence>
            <location name="AERORP" unit="IN"><x>2</x><y>3</y><z>4</z></location>
          </metrics>
          <mass_balance {convention}>
            <emptywt unit="KG">2</emptywt>
            <ixx unit="KG*M2">2</ixx><iyy unit="KG*M2">3</iyy><izz unit="KG*M2">4</izz>
            {products}
            <location name="CG" unit="M"><x>0</x><y>0</y><z>0</z></location>
            {point}
          </mass_balance>
          <propulsion>{tanks}</propulsion>
        </fdm_config>"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "example.xml"
            path.write_text(xml, encoding="utf-8")
            return read_aircraft_parameters(load_aircraft_xml(path, asset_root=root))

    def test_geometry_units_and_dry_parallel_axis_for_each_row(self):
        parameters = self.read(
            point="""
            <pointmass name="payload"><weight unit="KG">2</weight>
              <location unit="M"><x>2</x></location>
            </pointmass>
        """
        )
        geometry = parameters.geometry
        self.assertAlmostEqual(geometry.wing_area_m2, 0.9290304)
        self.assertAlmostEqual(geometry.wingspan_m, 1.2192)
        self.assertAlmostEqual(geometry.chord_m, 0.6096)
        self.assertAlmostEqual(geometry.wing_incidence_rad, 1.5707963267948966)
        torch.testing.assert_close(
            tensor(geometry.locations_frd_m["AERORP"]),
            tensor([-0.0508, 0.0762, -0.1016]),
        )
        dry = parameters.build_dry_mass(2, dtype=torch.float64)
        torch.testing.assert_close(dry.mass, tensor([4, 4]))
        torch.testing.assert_close(dry.cg_body, tensor([[-1, 0, 0], [-1, 0, 0]]))
        torch.testing.assert_close(
            dry.inertia, torch.diag(tensor([2, 7, 8])).expand(2, -1, -1)
        )
        self.assertIsNone(parameters.build_fuel_bank(2))

    def test_inertia_cross_product_conventions(self):
        products = """
            <ixy unit="KG*M2">0.2</ixy><ixz unit="KG*M2">0.1</ixz>
            <iyz unit="KG*M2">0.3</iyz>
        """
        for flag, expected in (
            ("true", [-0.2, 0.1, -0.3]),
            ("false", [0.2, -0.1, 0.3]),
        ):
            with self.subTest(flag=flag):
                parameters = self.read(
                    products=products,
                    convention=f'negated_crossproduct_inertia="{flag}"',
                )
                inertia = parameters.build_dry_mass(1, dtype=torch.float64).inertia[0]
                torch.testing.assert_close(
                    inertia[[0, 0, 1], [1, 2, 2]], tensor(expected)
                )

    def test_fuel_bank_uses_loaded_mass_locations_and_specific_inertia(self):
        parameters = self.read(
            tanks="""
            <tank type="FUEL">
              <location unit="M"><x>2</x></location>
              <capacity unit="KG">3</capacity><contents unit="KG">1</contents>
              <radius unit="M">0.5</radius><inertia_factor>2</inertia_factor>
            </tank>
        """
        )
        dry = parameters.build_dry_mass(2, dtype=torch.float64)
        fuel = parameters.build_fuel_bank(2, dtype=torch.float64)
        assert fuel is not None
        bank, contents = fuel
        torch.testing.assert_close(bank.capacity, tensor([[3], [3]]))
        torch.testing.assert_close(bank.unusable, tensor([[0], [0]]))
        torch.testing.assert_close(contents, tensor([[1], [1]]))
        contents[1, 0] = 0
        gross = bank.sample_mass(contents, torch.zeros_like(contents), dry)
        torch.testing.assert_close(gross.mass, tensor([3, 2]))
        torch.testing.assert_close(gross.cg_body, tensor([[-2 / 3, 0, 0], [0, 0, 0]]))
        expected_inertia = torch.diag_embed(
            tensor(
                [
                    [2.2, 3.2 + 8 / 3, 4.2 + 8 / 3],
                    [2, 3, 4],
                ]
            )
        )
        torch.testing.assert_close(gross.inertia, expected_inertia)

    def test_rejects_unmodeled_mass_and_tank_options(self):
        with self.assertRaises(UnsupportedModelError):
            self.read(point='<pointmass><form shape="tube"/></pointmass>')
        with self.assertRaisesRegex(UnsupportedModelError, "drain_location"):
            self.read(tanks='<tank type="FUEL"><drain_location/></tank>')
        with self.assertRaisesRegex(ValueError, "bounded contents"):
            self.read(
                tanks="""
                <tank type="FUEL"><capacity unit="KG">1</capacity>
                  <contents unit="KG">2</contents>
                </tank>
            """
            )

    def test_c172p_xml_mass_geometry_and_initial_fuel(self):
        parameters = read_aircraft_parameters(load_aircraft("c172p"))
        self.assertAlmostEqual(parameters.geometry.wing_area_m2, 174 * 0.09290304)
        self.assertAlmostEqual(parameters.geometry.wingspan_m, 35.8 * 0.3048)
        self.assertEqual(len(parameters.point_masses), 5)
        self.assertEqual(len(parameters.tanks), 2)
        dry = parameters.build_dry_mass(2, dtype=torch.float64)
        torch.testing.assert_close(dry.mass, tensor([1680, 1680]) * 0.45359237)
        fuel = parameters.build_fuel_bank(2, dtype=torch.float64)
        assert fuel is not None
        bank, contents = fuel
        torch.testing.assert_close(bank.capacity, tensor([[185, 185]] * 2) * 0.45359237)
        torch.testing.assert_close(contents, tensor([[100, 100]] * 2) * 0.45359237)
        gross = bank.sample_mass(contents, torch.zeros_like(contents), dry)
        torch.testing.assert_close(gross.mass, tensor([1880, 1880]) * 0.45359237)
        expected_cg = tensor(
            [
                -(1500 * 41 + 180 * 36 + 200 * 56),
                -180 * 14,
                -(1500 * 36.5 + 180 * 24 + 200 * 59.4),
            ]
        ) * (0.0254 / 1880)
        torch.testing.assert_close(gross.cg_body, expected_cg.expand(2, -1))


class PropellerXmlTests(unittest.TestCase):
    def read_mount(self, *, extra="", thrust="0 0.06", power="0 0.05"):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "engine").mkdir()
            (root / "test.xml").write_text(
                """
                <fdm_config><propulsion><engine><thruster file="test">
                    <location unit="M"><x>-2</x><y>0.5</y><z>1</z></location>
                    <orient unit="DEG"><z>90</z></orient>
                    <sense>-1</sense>
                    <p_factor>5</p_factor>
                </thruster></engine></propulsion></fdm_config>
            """,
                encoding="utf-8",
            )
            (root / "engine/test.xml").write_text(
                f"""
                <propeller>
                    <diameter unit="M">1</diameter><ixx unit="KG*M2">0.3</ixx>
                    <table name="C_THRUST" type="internal"><tableData>
                        {thrust}
                    </tableData></table>
                    <table name="C_POWER" type="internal"><tableData>
                        {power}
                    </tableData></table>
                    {extra}
                </propeller>
            """,
                encoding="utf-8",
            )
            return read_fixed_pitch_propellers(
                load_aircraft_xml("test.xml", asset_root=root)
            )

    def test_c172p_loads_signed_thrust_and_independent_mach_corrections(self):
        (definition,) = read_fixed_pitch_propellers(load_aircraft("c172p"))
        self.assertAlmostEqual(definition.diameter_m, 1.905)
        self.assertAlmostEqual(
            definition.inertia_kg_m2, 1.67 * 4.4482216152605 * 0.3048
        )
        self.assertEqual(definition.spin, 1)
        self.assertAlmostEqual(definition.p_factor_m, 0.127)
        torch.testing.assert_close(
            tensor(definition.location_frd_m), tensor([0.95758, 0.0, -0.67564])
        )

        propeller = definition.build_propeller(2, dtype=torch.float64)
        diameter = 1.905
        turns = 25.0
        omega = tensor([turns, turns]) * (2 * math.pi)
        axial = tensor([1.0, 1.2]) * turns * diameter
        speed_of_sound = torch.hypot(0.5 * diameter * omega, axial) / tensor(
            [0.9, 1.05]
        )
        zero = torch.zeros((2, 3), dtype=torch.float64)
        velocity = torch.stack((axial, zero[:, 1], zero[:, 2]), dim=1)
        loads = propeller.evaluate(
            omega,
            velocity,
            tensor([1.0, 1.0]),
            zero,
            zero,
            speed_of_sound=speed_of_sound,
        )
        self.assertEqual(loads.valid.tolist(), [True, True])
        expected_thrust = tensor([0.024 * 0.95, -0.006 * 0.8]) * turns**2 * diameter**4
        expected_power = tensor([0.0282 * 1.2, 0.0155 * 1.8]) * turns**3 * diameter**5
        torch.testing.assert_close(loads.wrench.force_body[:, 0], expected_thrust)
        torch.testing.assert_close(loads.shaft_power, expected_power)
        torch.testing.assert_close(loads.load_torque, expected_power / omega)

    def test_yawed_mount_and_p_factor_use_disk_inflow_and_frd_lever_arm(self):
        (definition,) = self.read_mount(
            extra="<ct_factor>2</ct_factor><cp_factor>0.5</cp_factor>"
        )
        propeller = definition.build_propeller(2, dtype=torch.float64)
        omega = tensor([20 * math.pi] * 2)
        velocity = tensor([[-3, 8, 4], [0, 8, 0]])
        density = tensor([1.0, 1.0])
        zero = torch.zeros_like(velocity)
        loads = propeller.evaluate(omega, velocity, density, zero, zero)
        self.assertEqual(loads.valid.tolist(), [True, True])
        thrust = 100 * 0.06 * 2
        torque = 100 * 0.05 * 0.5 / (2 * math.pi)
        induced = math.sqrt(8**2 / 4 + thrust / (2 * math.pi / 4)) - 4
        scale = -0.127 * math.atan2(5, 8 + induced) / 5
        torch.testing.assert_close(
            loads.wrench.force_body, tensor([[0, thrust, 0]] * 2)
        )
        torch.testing.assert_close(loads.induced_velocity, tensor([induced, induced]))
        torch.testing.assert_close(
            loads.wrench.moment_body,
            tensor(
                [
                    [(1 + 3 * scale) * thrust, torque, 2 * thrust],
                    [thrust, torque, 2 * thrust],
                ]
            ),
        )
        axial_only = propeller.evaluate(
            omega, tensor([[0, 8, 0]] * 2), density, zero, zero
        )
        torch.testing.assert_close(
            axial_only.wrench.moment_body[0], loads.wrench.moment_body[1]
        )

    def test_shaft_forwards_sound_speed_and_masks_only_the_bad_row(self):
        (definition,) = read_fixed_pitch_propellers(load_aircraft("c172p"))
        propeller = definition.build_propeller(2, dtype=torch.float64)
        rotor = DynamicPropeller(propeller)
        omega = tensor([100.0, 100.0])
        density = tensor([1.2, 1.2])
        velocity = tensor([[30, 0, 0], [30, 0, 0]])
        zero = torch.zeros_like(velocity)
        with self.assertRaisesRegex(ValueError, "speed_of_sound"):
            propeller.evaluate(omega, velocity, density, zero, zero)
        sound = tensor([110.0, 0.0])
        loads = propeller.evaluate(
            omega, velocity, density, zero, zero, speed_of_sound=sound
        )
        drive = loads.load_torque.nan_to_num()
        result = rotor.evaluate(
            rotor.absolute_speed(omega, zero),
            drive,
            velocity,
            density,
            zero,
            zero,
            speed_of_sound=sound,
        )
        self.assertEqual(result.valid.tolist(), [True, False])
        torch.testing.assert_close(result.absolute_speed_dot[0], tensor(0.0))
        torch.testing.assert_close(result.load_torque[0], loads.load_torque[0])
        self.assertTrue(result.wrench.force_body[1].isnan().all().item())

    def test_signed_disk_solution_with_negative_radicand(self):
        (definition,) = self.read_mount(thrust="0 -0.1")
        propeller = definition.build_propeller(1, dtype=torch.float64)
        zero = tensor([[0, 0, 0]])
        loads = propeller.evaluate(
            tensor([20 * math.pi]), tensor([[0, 1, 0]]), tensor([1.0]), zero, zero
        )
        self.assertEqual(loads.valid.tolist(), [True])
        expected = -0.5 - math.sqrt(10 / (2 * math.pi / 4) - 0.25)
        torch.testing.assert_close(loads.induced_velocity, tensor([expected]))

    def test_rejects_unsupported_propeller_pitch_gear_and_table_dimensions(self):
        with self.assertRaisesRegex(UnsupportedModelError, "Variable propeller pitch"):
            self.read_mount(extra="<minpitch>22</minpitch><maxpitch>30</maxpitch>")
        with self.assertRaisesRegex(UnsupportedModelError, "gear ratio"):
            self.read_mount(extra="<gearratio>2</gearratio>")
        with self.assertRaisesRegex(UnsupportedModelError, "two columns"):
            self.read_mount(power="0 0.05 0.06")


if __name__ == "__main__":
    unittest.main()
