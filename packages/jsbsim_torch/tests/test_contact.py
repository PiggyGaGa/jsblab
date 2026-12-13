"""TST-331: analytical compliant loads, friction work and CG/frame transfers."""

import math

import torch
from jsbsim_torch import FlightState
from jsbsim_torch.dynamics import PlaneSurface, PointContact
from jsbsim_torch.math.rotation import from_euler, rotate
from support import TensorTest


class ContactTests(TensorTest):
    def contact(
        self, n=1, *, points=None, normal=None, velocity=None, dtype=torch.float64
    ):
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0]] * n, dtype),
            self.tensor(normal or [[0.0, 0.0, -1.0]] * n, dtype),
            None if velocity is None else self.tensor(velocity, dtype),
        )
        points = self.tensor(points or [[[0.0, 0.0, 0.0]]] * n, dtype)
        shape = points.shape[:2]
        return PointContact(
            points,
            torch.full(shape, 100.0, device=self.device, dtype=dtype),
            torch.full(shape, 10.0, device=self.device, dtype=dtype),
            torch.full(shape, 0.5, device=self.device, dtype=dtype),
            torch.full(shape, 0.2, device=self.device, dtype=dtype),
            surface,
        )

    def evaluate(self, contact, state, cg=None):
        if cg is None:
            cg = torch.zeros_like(state.position_ned)
        return contact.evaluate(
            state,
            cg,
            torch.zeros(
                state.data.shape[0], device=self.device, dtype=state.data.dtype
            ),
        )

    def test_separation_touching_compression_rebound_and_no_adhesion(self):
        contact = self.contact(5)
        state = FlightState.zeros(5, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = self.tensor([-0.1, 0.0, 0.1, 0.1, 0.1])
        state.velocity_body[:, 2] = self.tensor([5.0, 5.0, 2.0, -0.5, -2.0])
        result = self.evaluate(contact, state)
        self.close(result.normal_load, [[0.0], [0.0], [30.0], [5.0], [0.0]])
        self.close(result.wrench.force_body[:, 2], [0.0, 0.0, -30.0, -5.0, 0.0])
        self.close(
            result.in_contact[:, 0], [False, False, True, True, True], atol=0, rtol=0
        )

    def test_friction_bound_opposes_slip_and_vanishes_at_rest(self):
        contact = self.contact(3)
        state = FlightState.zeros(3, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = 0.1
        state.velocity_body[:, 0] = self.tensor([3.0, -3.0, 0.0])
        result = self.evaluate(contact, state)
        f = 15 / math.sqrt(9.04)
        self.close(
            result.wrench.force_body,
            [[-f, 0.0, -10.0], [f, 0.0, -10.0], [0.0, 0.0, -10.0]],
        )
        self.assertTrue(
            bool(
                (result.wrench.force_body[:, 0] * state.velocity_body[:, 0] <= 0).all()
            )
        )
        self.assertTrue(
            bool(
                (
                    result.wrench.force_body[:, 0].abs()
                    <= 0.5 * result.normal_load[:, 0]
                ).all()
            )
        )

    def test_inclined_normal_load_and_rotated_body_force(self):
        a = 1 / math.sqrt(2)
        contact = self.contact(normal=[[a, 0.0, -a]])
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.position_ned[:] = self.tensor([[-0.1 * a, 0.0, 0.1 * a]])
        state.data[:, 6:10] = from_euler(self.tensor([[0.0, 0.0, math.pi / 2]]))
        result = self.evaluate(contact, state)
        self.close(result.normal_load, [[10.0]])
        self.close(result.wrench.force_body, [[0.0, -10 * a, -10 * a]])

    def test_moving_surface_relative_normal_and_tangent_velocity(self):
        contact = self.contact(velocity=[[2.0, 0.0, -1.0]])
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = 0.1
        result = self.evaluate(contact, state)
        self.close(result.normal_load, [[20.0]])
        self.close(result.tangent_velocity_ned, [[[-2.0, 0.0, 0.0]]])
        self.close(result.wrench.force_body, [[20 / math.sqrt(4.04), 0.0, -20.0]])

    def test_point_rotation_multiple_contacts_and_moment_about_current_cg(self):
        contact = self.contact(points=[[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = 0.1
        state.omega_body[:, 1] = 0.5
        result = self.evaluate(contact, state)
        self.close(result.normal_load, [[5.0, 15.0]])
        self.close(result.wrench.force_body, [[0.0, 0.0, -20.0]])
        self.close(result.wrench.moment_body, [[0.0, -10.0, 0.0]])

    def test_body_datum_shift_and_body_world_rotation_invariance(self):
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = 0.1
        state.velocity_body[:, 0] = 1.0
        first = self.evaluate(self.contact(points=[[[1.0, 2.0, 0.0]]]), state)
        offset = self.tensor([[4.0, -3.0, 2.0]])
        shifted = self.evaluate(
            self.contact(points=[[[5.0, -1.0, 2.0]]]), state, offset
        )
        self.close(shifted.wrench.force_body, first.wrench.force_body)
        self.close(shifted.wrench.moment_body, first.wrench.moment_body)
        # A yaw rotation preserves the same isotropic flat-plane world wrench.
        state.data[:, 6:10] = from_euler(self.tensor([[0.0, 0.0, math.pi / 2]]))
        state.velocity_body[:] = self.tensor([[0.0, -1.0, 0.0]])
        yawed = self.evaluate(self.contact(points=[[[2.0, -1.0, 0.0]]]), state)
        self.close(
            rotate(state.quaternion, yawed.wrench.force_body), first.wrench.force_body
        )
        self.close(
            rotate(state.quaternion, yawed.wrench.moment_body), first.wrench.moment_body
        )

    def test_nonfinite_or_degenerate_row_is_not_hidden_when_separated(self):
        contact = self.contact(4)
        state = FlightState.zeros(4, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = -0.1
        state.velocity_body[1, 0] = torch.nan
        state.data[2, 6:10] = 0.0
        cg = self.tensor([[0.0, 0.0, 0.0]] * 4)
        cg[3, 0] = torch.inf
        result = self.evaluate(contact, state, cg)
        self.close(result.valid, [True, False, False, False], atol=0, rtol=0)
        self.close(result.wrench.force_body[:1], [[0.0, 0.0, 0.0]])
        self.assertTrue(bool(torch.isnan(result.wrench.force_body[1:]).all()))

    def test_float32_batch_single_and_configuration_ownership(self):
        for dtype in (torch.float32, torch.float64):
            contact = self.contact(2, dtype=dtype)
            state = FlightState.zeros(2, device=self.device, dtype=dtype)
            state.position_ned[:, 2] = 0.125
            before = state.data.clone()
            result = self.evaluate(contact, state)
            single = self.evaluate(
                self.contact(dtype=dtype), FlightState(state.data[:1].clone())
            )
            self.close(
                result.wrench.force_body[:1], single.wrench.force_body, atol=1e-6
            )
            result.force_body_points.zero_()
            result.normal_load.zero_()
            self.close(
                self.evaluate(contact, state).normal_load, [[12.5], [12.5]], atol=1e-6
            )
            self.close(state.data, before, atol=0, rtol=0)
        points = self.tensor([[[0.0, 0.0, 0.0]]])
        k, c, mu, speed = (self.tensor([[value]]) for value in (100.0, 10.0, 0.5, 0.2))
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0]]), self.tensor([[0.0, 0.0, -1.0]])
        )
        owned = PointContact(points, k, c, mu, speed, surface)
        points.fill_(100.0)
        k.zero_()
        c.zero_()
        mu.zero_()
        speed.zero_()
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        state.position_ned[:, 2] = 0.125
        self.close(self.evaluate(owned, state).normal_load, [[12.5]])

    def test_invalid_parameters_and_metadata_raise(self):
        points = self.tensor([[[0.0, 0.0, 0.0]]])
        surface = PlaneSurface(
            self.tensor([[0.0, 0.0, 0.0]]), self.tensor([[0.0, 0.0, -1.0]])
        )
        for values in (
            (0.0, 1.0, 0.5, 0.1),
            (1.0, -1.0, 0.5, 0.1),
            (1.0, 1.0, -0.5, 0.1),
            (1.0, 1.0, 0.5, 0.0),
            (torch.nan, 1.0, 0.5, 0.1),
        ):
            with self.assertRaises(ValueError):
                PointContact(points, *(self.tensor([[x]]) for x in values), surface)
        with self.assertRaises(ValueError):
            PointContact(
                points,
                self.tensor([100.0]),
                self.tensor([[10.0]]),
                self.tensor([[0.5]]),
                self.tensor([[0.1]]),
                surface,
            )
        state = FlightState.zeros(1, device=self.device, dtype=torch.float64)
        with self.assertRaises(ValueError):
            self.contact().evaluate(
                state, self.tensor([[0.0, 0.0, 0.0]], torch.float32), self.tensor([0.0])
            )
