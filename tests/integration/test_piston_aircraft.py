"""TST-352/353/354: piston power, routed fuel, and C172P powered dynamics."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from jsblab.asset_zoo import load_aircraft
from jsbsim_torch.dynamics.fuel import FuelTankBank
from jsbsim_torch.dynamics.mass import MassProperties
from jsbsim_torch.dynamics.piston import PistonEngine
from jsbsim_torch.dynamics.state import FlightState
from jsbsim_torch.models import (
    build_piston_aircraft_simulation,
    load_aircraft_xml,
    read_piston_engines,
)
from jsbsim_torch.sim import SimulationConfig
from jsbsim_torch.sim.fuel import RoutedFuelMassDynamics


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


class PistonTests(unittest.TestCase):
    def test_c172p_engine_at_rated_speed_matches_independent_si_calculation(self):
        (definition,) = read_piston_engines(load_aircraft("c172p"))
        self.assertEqual(definition.feeds, (0, 1))
        self.assertAlmostEqual(definition.rated_power_w, 160 * 745.6998715822702)
        engine = PistonEngine(definition.parameters, dtype=torch.float64)
        standard_pa = 101_320.73
        temperature = 288.15
        mixture = 0.08 * 14.7 * standard_pa / (1.3 * 101_325)
        gas = engine.demand(
            tensor([90 * math.pi]),
            tensor([1]),
            tensor([mixture]),
            tensor([standard_pa]),
            tensor([temperature]),
            tensor([0]),
        )
        loads = engine.evaluate(gas)
        manifold = 28.5 * 3386.38
        self.assertAlmostEqual(loads.manifold_pressure.item(), manifold, places=8)
        displaced_per_second = 320 * 0.0254**3 * (2700 / 120)
        pressure_ratio = standard_pa / manifold
        eta = 0.85 * (0.3 / 1.3 + (8.5 - pressure_ratio) / (1.3 * 7.5))
        expected_fuel = (
            displaced_per_second * eta * manifold / (287.3 * temperature) * 0.08
        )
        self.assertAlmostEqual(loads.fuel_demand.item(), expected_fuel, places=12)
        indicated = expected_fuel * 745.6998715822702 * 3600 / (0.32 * 0.45359237)
        mean_piston_speed = 2 * 4.375 * 0.0254 * 2700 / 60
        fmep = 46_500 + 18_400 * mean_piston_speed
        pmep = (manifold - standard_pa) * 0.85
        expected_power = (
            indicated - 1.5 * 745.6998715822702 + (pmep - fmep) * displaced_per_second
        )
        self.assertAlmostEqual(loads.shaft_power.item(), expected_power, places=7)
        self.assertAlmostEqual(
            loads.shaft_torque.item(), expected_power / (90 * math.pi), places=9
        )

    def test_missing_bsfc_uses_the_rated_calibration_for_c172r(self):
        (definition,) = read_piston_engines(load_aircraft("c172r"))
        self.assertEqual(definition.feeds, (0, 1))
        pumping = (29.92 - 28.5) * 3386.38 * 0.85
        mean_speed = 2 * 4.375 * 0.0254 * 2700 / 60
        friction = 46_500 + 18_400 * mean_speed
        loss_hp = (pumping + friction) * (360 * 0.0254**3) * 2700 / (4 * 22371)
        native_bsfc = (1.1 * 360 * 2700 * 0.85 * 28.5 / 29.92 / 9411) / (
            180 + loss_hp - 1.5
        )
        expected = native_bsfc * 0.45359237 / (745.6998715822702 * 3600)
        self.assertAlmostEqual(
            definition.parameters.indicated_sfc_kg_j, expected, places=13
        )

    def test_engine_response_to_throttle_mixture_delivery_and_invalid_air(self):
        (definition,) = read_piston_engines(load_aircraft("c172p"))
        engine = PistonEngine(definition.parameters, dtype=torch.float64)
        operating = engine.demand(
            tensor([220] * 5),
            tensor([1, 0.5, 1, 1, 1]),
            tensor([0.9, 0.9, 0, 0.9, 0.9]),
            tensor([101_325] * 4 + [-1]),
            tensor([288] * 5),
            tensor([0] * 5),
        )
        supplied = operating.fuel_rate.clone()
        supplied[3] *= 0.4
        results = engine.evaluate(operating, fuel_delivery=supplied)
        self.assertEqual(results.valid.tolist(), [True, True, True, True, False])
        self.assertGreater(results.fuel_demand[0], results.fuel_demand[1])
        self.assertGreater(results.shaft_power[0], results.shaft_power[1])
        self.assertEqual(results.fuel_demand[2], 0)
        self.assertLess(results.shaft_power[2], 0)
        self.assertLess(results.shaft_power[3], results.shaft_power[0])
        self.assertTrue(results.shaft_power[4].isnan().item())

    def test_engine_import_reports_invalid_feed_indices(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "engine").mkdir()
            (root / "engine/test.xml").write_text("<piston_engine/>", encoding="utf-8")
            for feed in (
                "<feed>1</feed>",
                "<feed>0.5</feed>",
                "<feed>0</feed><feed>0</feed>",
                "",
            ):
                with self.subTest(feed=feed):
                    (root / "airframe.xml").write_text(
                        f'<fdm_config><propulsion><engine file="test">{feed}</engine>'
                        '<tank type="FUEL"/></propulsion></fdm_config>',
                        encoding="utf-8",
                    )
                    model = load_aircraft_xml("airframe.xml", asset_root=root)
                    with self.assertRaisesRegex(ValueError, "feed"):
                        read_piston_engines(model)


class RoutedFuelTests(unittest.TestCase):
    def test_shared_tanks_redistribute_deficits_and_reserve_rows_independently(self):
        zeros = tensor([[0, 0, 0]] * 3)
        tanks = FuelTankBank(
            tensor([[5, 5, 5]] * 3),
            tensor([[0.5, 0.5, 0.5]] * 3),
            torch.zeros((3, 3, 3), dtype=torch.float64),
            torch.zeros((3, 3, 3, 3), dtype=torch.float64),
        )
        dry = MassProperties(
            tensor([10, 10, 10]),
            zeros,
            torch.eye(3, dtype=torch.float64).repeat(3, 1, 1),
        )
        requested = tensor([[3, 2]] * 3)
        model = RoutedFuelMassDynamics(
            (), tanks, lambda _: requested, ((0, 1), (1, 2)), model_id="fixture"
        )
        initial = model.layout.new_state(3, dtype=torch.float64)
        model.layout.view(initial.systems, "fuel")[:, :3] = tensor(
            [
                [2, 4, 4],
                [0.5, 1.5, 0.5],
                [0.75, 4, 0.5],
            ]
        )
        prepared = FlightState(
            model.prepare_step(initial, zeros, zeros[:, 0], dry, 1.0)
        )
        flow = model.layout.view(prepared.systems, "fuel")[:, 3:]
        delivery = model.layout.view(prepared.systems, "fuel_delivery")
        torch.testing.assert_close(
            flow, tensor([[1.5, 2.5, 1], [0, 1, 0], [0.25, 3.5, 0]])
        )
        torch.testing.assert_close(delivery, tensor([[3, 2], [1, 0], [3, 0.75]]))
        torch.testing.assert_close(flow.sum(-1), delivery.sum(-1))
        torch.testing.assert_close(
            model.layout.view(initial.systems, "fuel")[:, 3:], zeros
        )


class C172pPowertrainTests(unittest.TestCase):
    def build(self, fuel, *, dtype=torch.float64):
        body = FlightState.zeros(len(fuel), dtype=dtype)
        body.position_ned[:, 2] = -800.0
        body.velocity_body[:, 0] = 35.0
        initial_shaft = torch.full((len(fuel), 1), 2000 * math.pi / 30, dtype=dtype)
        return build_piston_aircraft_simulation(
            load_aircraft("c172p"),
            body,
            initial_shaft_speed=initial_shaft,
            initial_fuel=torch.tensor(fuel, dtype=dtype),
            config=SimulationConfig(dt=0.01),
        )

    def signals(self, aircraft):
        state = aircraft.simulation.read_state()
        model = aircraft.model
        fuel = model.layout.view(state.systems, "fuel")[:, :2]
        shaft = model.layout.view(state.systems, "shaft")[:, 0]
        delivery = model.layout.view(state.systems, "fuel_delivery")[:, 0]
        return fuel, shaft, delivery

    def test_c172p_power_fuel_and_thrust_couple_in_one_batch(self):
        initial = tensor([[40, 40], [40, 40], [0, 40], [0, 0]])
        aircraft = self.build(initial.tolist())
        controls = tensor([[1, 0.89], [1, 0], [1, 0.89], [1, 0.89]])
        mass = aircraft.simulation.mass_properties().mass
        shaft_initial = self.signals(aircraft)[1]
        step = aircraft.step(controls)
        self.assertEqual(step.fault_codes.tolist(), [0, 0, 0, 0])
        fuel, shaft, delivery = self.signals(aircraft)
        used = initial - fuel
        self.assertGreater(shaft[0], shaft_initial[0])
        self.assertLess(shaft[1], shaft_initial[1])
        self.assertLess(shaft[3], shaft_initial[3])
        self.assertGreater(delivery[0], 0)
        self.assertEqual(delivery[1], 0)
        self.assertEqual(delivery[3], 0)
        torch.testing.assert_close(used.sum(-1), delivery * 0.01, rtol=0, atol=2e-13)
        torch.testing.assert_close(used[0, 0], used[0, 1])
        self.assertEqual(used[2, 0], 0)
        torch.testing.assert_close(used[2, 1], used[0].sum())
        torch.testing.assert_close(
            aircraft.simulation.mass_properties().mass,
            mass - used.sum(-1),
            rtol=0,
            atol=2e-12,
        )
        state = aircraft.simulation.read_state()
        self.assertTrue((state.velocity_body[:, 0] > 35).all().item())

    def test_c172p_depletion_checkpoint_and_indexed_reset(self):
        aircraft = self.build([[1e-5, 0], [40, 40]])
        controls = tensor([[1, 0.89], [1, 0.89]])
        first = aircraft.step(controls)
        self.assertEqual(first.fault_codes.tolist(), [0, 0])
        fuel, shaft, delivery = self.signals(aircraft)
        self.assertEqual(fuel[0].tolist(), [0, 0])
        self.assertAlmostEqual(delivery[0].item(), 0.001, places=12)
        self.assertLess(delivery[0], delivery[1])
        self.assertLess(shaft[0], shaft[1])

        checkpoint = aircraft.state_dict()
        second = aircraft.step(controls)
        self.assertEqual(second.fault_codes.tolist(), [0, 0])
        self.assertEqual(self.signals(aircraft)[2][0], 0)
        expected = aircraft.simulation.read_state().data
        aircraft.load_state_dict(checkpoint)
        aircraft.step(controls)
        torch.testing.assert_close(
            aircraft.simulation.read_state().data, expected, rtol=0, atol=0
        )
        aircraft.reset([0])
        reset_fuel, _, reset_delivery = self.signals(aircraft)
        torch.testing.assert_close(reset_fuel[0], tensor([1e-5, 0]))
        self.assertEqual(reset_delivery[0], 0)
        torch.testing.assert_close(
            aircraft.simulation.read_state().data[1], expected[1], rtol=0, atol=0
        )

    def test_c172p_float32_batch_advances(self):
        aircraft = self.build([[40, 40], [0, 40]], dtype=torch.float32)
        controls = torch.tensor([[0.9, 0.89], [0.9, 0.89]], dtype=torch.float32)
        for _ in range(8):
            self.assertEqual(aircraft.step(controls).fault_codes.tolist(), [0, 0])
        fuel, shaft, _ = self.signals(aircraft)
        self.assertEqual(shaft.dtype, torch.float32)
        self.assertTrue((fuel[:, 1] < 40).all().item())


if __name__ == "__main__":
    unittest.main()
