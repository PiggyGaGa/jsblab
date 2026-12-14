"""TST-355/356/394: XML controls and relocated basic-control task behavior."""

import math
import unittest
from copy import deepcopy

import torch
from jsblab.asset_zoo import load_aircraft
from jsblab.envs import ManagerBasedRlEnv
from jsblab.tasks.basic_control.mdp import (
    standard_track_reward,
    track_error_deg,
    track_observation,
)
from jsblab.tasks.registry import load_env_cfg
from jsbsim_torch import FlightState
from jsbsim_torch.models.flight_control_xml import FlightControls


class FlightControlsTests(unittest.TestCase):
    def test_c172p_xml_clips_the_trim_sum_and_maps_signed_surface_deflections(self):
        root = load_aircraft("c172p").aircraft.root.find("flight_control")
        assert root is not None
        fcs = FlightControls(root, {"fcs/flap-pos-deg": 0})
        zeros = torch.zeros(3)
        inputs = {name: zeros for name in fcs.inputs}
        inputs.update(
            {
                "fcs/aileron-cmd-norm": torch.tensor([-1.0, 0, 1.0]),
                "fcs/elevator-cmd-norm": torch.tensor([-0.8, 0, 0.8]),
                "fcs/pitch-trim-cmd-norm": torch.tensor([-0.4, 0, 0.4]),
                "fcs/rudder-cmd-norm": torch.tensor([-0.5, 0, 0.5]),
            }
        )
        values = fcs.evaluate(inputs, zeros)
        torch.testing.assert_close(
            values["fcs/elevator-pos-rad"], 0.01745 * torch.tensor([-28, 0, 23])
        )
        torch.testing.assert_close(
            values["fcs/left-aileron-pos-rad"], 0.01745 * torch.tensor([-20, 0, 15])
        )
        torch.testing.assert_close(
            values["fcs/right-aileron-pos-rad"], 0.01745 * torch.tensor([20, 0, -15])
        )
        torch.testing.assert_close(
            values["fcs/rudder-pos-rad"], 0.01745 * torch.tensor([-8, 0, 8])
        )
        torch.testing.assert_close(values["fcs/flap-pos-deg"], zeros)


class TrackTaskTests(unittest.TestCase):
    def test_observation_reward_and_angle_boundaries(self):
        state = FlightState.zeros(2, dtype=torch.float64)
        state.position_ned[:, 2] = -0.3048 * torch.tensor(
            [5000, 5150], dtype=torch.float64
        )
        state.velocity_body[:] = 0.3048 * torch.tensor(
            [[200, 0, 0], [100, 100, 0]], dtype=torch.float64
        )
        state.omega_body[:, 2] = math.pi
        obs = track_observation(
            state, 5000, torch.tensor([180, 37], dtype=torch.float64)
        )
        torch.testing.assert_close(
            obs,
            torch.tensor(
                [
                    [5000, 0, 0, 200, 0, 0, 0, 0, math.pi, 0, 180],
                    [5150, 0, 0, 100, 100, 0, 0, 0, math.pi, 150, 8],
                ],
                dtype=torch.float64,
            ),
        )
        torch.testing.assert_close(
            standard_track_reward(obs),
            torch.tensor(
                [
                    0.5 * (1 + 8 / 188),
                    0.5,
                ],
                dtype=torch.float64,
            ),
        )
        torch.testing.assert_close(
            track_error_deg(torch.tensor([359.0, 1]), torch.tensor([1.0, 359])),
            torch.tensor([-2.0, 2.0]),
        )

    def test_c172p_uses_finite_horizon_and_final_observations(self):
        cfg = load_env_cfg("Jsblab-Heading-C172P")
        cfg.scene.num_envs = 2
        env = ManagerBasedRlEnv(cfg, "cpu")
        self.assertEqual(env.num_actions, 3)
        self.assertEqual(env.max_episode_length, 299)
        self.assertAlmostEqual(env.step_dt, 0.2)
        initial = env.get_observations()["actor"]
        self.assertEqual(list(initial.shape), [2, 11])
        torch.testing.assert_close(
            initial[:, -2:], torch.zeros((2, 2)), atol=0.002, rtol=0
        )
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0])
        env.episode_length_buf[0] = 298
        obs, reward, terminated, truncated, extras = env.step(torch.zeros((2, 3)))
        self.assertEqual(extras["fault_codes"].tolist(), [0, 0])
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertEqual(truncated.tolist(), [False, False])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 1])
        torch.testing.assert_close(
            reward, standard_track_reward(extras["final_obs"]["actor"])
        )
        torch.testing.assert_close(obs["actor"][0], initial[0])
        torch.testing.assert_close(obs["actor"][1], extras["final_obs"]["actor"][1])
        self.assertFalse(torch.equal(obs["actor"][0], extras["final_obs"]["actor"][0]))

    def test_turn_targets_share_seed_and_reset_only_selected_rows(self):
        cfg = load_env_cfg("Jsblab-Turn-C172P")
        cfg.scene.num_envs = 3
        cfg.decimation = 1
        cfg.seed = 192
        left = ManagerBasedRlEnv(deepcopy(cfg), "cpu")
        right = ManagerBasedRlEnv(deepcopy(cfg), "cpu")
        right.get_observations()
        initial = left.get_observations()["actor"].clone()
        torch.testing.assert_close(initial, right.get_observations()["actor"])
        reset, _ = left.reset(env_ids=torch.tensor([2, 0]))
        check, _ = right.reset(env_ids=torch.tensor([0, 2]))
        torch.testing.assert_close(reset["actor"], check["actor"])
        torch.testing.assert_close(reset["actor"][1], initial[1])
        self.assertNotEqual(reset["actor"][0, -1].item(), initial[0, -1].item())
        self.assertEqual(left.runtime.episodes.tolist(), [1, 0, 1])


if __name__ == "__main__":
    unittest.main()
