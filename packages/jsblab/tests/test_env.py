"""TST-339–346 exercise the port with a three-row synthetic point-force model."""

from importlib.metadata import version
from platform import python_version
import unittest

import torch
from jsbsim_torch import FlightState, SimulationConfig
from jsbsim_torch.models import build_simulation
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel, RNNModel
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import RolloutStorage

from jsblab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from jsblab.managers import (
    ActionTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from jsblab.rl import FinalObservationPPO, RslRlVecEnvWrapper
from jsblab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg


def north_position(env):
    return env.read_state().position_ned[:, :1]


def forward_speed(env):
    return env.read_state().velocity_body[:, :1]


class ResetCount:
    def __init__(self, cfg, env):
        self.count = torch.zeros((env.num_envs, 1), dtype=env.dtype, device=env.device)

    def reset(self, *, env_ids):
        self.count[env_ids] += 1

    def __call__(self, env):
        return self.count


def make_env(
    *, horizon=2, finite=False, dtype=torch.float32, fault_obs=False,
    control_layout=None, actor_group=None, **task_options,
):
    runtime = build_simulation(
        {
            "format": "generic-flight-model/v1",
            "model_id": "jsblab-point-force-test",
            "units": "SI",
            "controls": {"forward_force": 1} if control_layout is None else control_layout,
            "mass": {
                "mass": 1.0,
                "cg": [0.0, 0.0, 0.0],
                "inertia": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "inertia_convention": "locked",
            },
            "components": [
                {
                    "kind": "point_loads",
                    "name": "load",
                    "axes": [[1.0, 0.0, 0.0]],
                    "points": [[0.0, 0.0, 0.0]],
                    "thrust": "control/forward_force",
                }
            ],
        },
        num_envs=3,
        config=SimulationConfig(dt=0.1, decimation=2),
        dtype=dtype,
    )
    actor = {
        "north": ObservationTermCfg(func=north_position, scale=(2.0,)),
        "speed": ObservationTermCfg(func=forward_speed),
    }
    if fault_obs:
        actor["invalid"] = ObservationTermCfg(
            func=lambda env: forward_speed(env).masked_fill(env.last_action < -0.5, torch.nan)
        )

    cfg = ManagerBasedRlEnvCfg(
        max_episode_length=horizon,
        is_finite_horizon=finite,
        clip_actions=1.0,
        observations={
            "actor": ObservationGroupCfg(terms=actor) if actor_group is None else actor_group,
            "critic": ObservationGroupCfg(
                terms={
                    "state": ObservationTermCfg(func=lambda env: env.read_state().data),
                    "resets": ObservationTermCfg(func=ResetCount),
                }
            ),
        },
        rewards={
            "speed": RewardTermCfg(func=lambda env: forward_speed(env)[:, 0], weight=2.0),
            "step": RewardTermCfg(
                func=lambda env: torch.ones_like(env.last_action[:, 0]),
                weight=3.0,
                scale_by_dt=False,
            ),
            "finish": RewardTermCfg(
                func=lambda env: env.reset_terminated.to(env.dtype),
                weight=5.0,
                scale_by_dt=False,
            ),
        },
        terminations={
            "too_fast": TerminationTermCfg(func=lambda env: forward_speed(env)[:, 0] > 0.15),
        },
        **task_options,
    )
    return ManagerBasedRlEnv(cfg, runtime)


class BatchedEnvTests(unittest.TestCase):
    def test_mixed_endings_keep_the_final_transition(self):
        env = make_env()
        prior = env.get_observations()
        env.episode_length_buf.copy_(torch.tensor([1, 1, 0]))
        actions = torch.tensor([[2.0], [-2.0], [0.25]])
        obs, reward, terminated, truncated, extras = env.step(actions)

        torch.testing.assert_close(terminated, torch.tensor([True, False, False]))
        torch.testing.assert_close(truncated, torch.tensor([False, True, False]))
        torch.testing.assert_close(
            extras["termination_terms"]["episode_limit"], torch.tensor([True, True, False])
        )
        torch.testing.assert_close(
            extras["final_obs"]["actor"],
            torch.tensor([[0.04, 0.2], [-0.04, -0.2], [0.01, 0.05]]),
        )
        torch.testing.assert_close(obs["actor"], torch.tensor([[0.0, 0.0]] * 2 + [[0.01, 0.05]]))
        torch.testing.assert_close(prior["actor"], torch.zeros((3, 2)))
        torch.testing.assert_close(env.sim.physics_steps, torch.tensor([0, 0, 2]))
        torch.testing.assert_close(env.runtime.episodes, torch.tensor([1, 1, 0]))
        torch.testing.assert_close(env.episode_length_buf, torch.tensor([0, 0, 1]))
        torch.testing.assert_close(extras["log"]["/episode/length"], torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(reward, torch.tensor([8.08, 2.92, 3.02]))
        torch.testing.assert_close(sum(extras["reward_terms"].values()), reward)
        torch.testing.assert_close(
            extras["processed_actions"], torch.tensor([[1.0], [-1.0], [0.25]])
        )
        actions.zero_()
        torch.testing.assert_close(extras["raw_actions"], torch.tensor([[2.0], [-2.0], [0.25]]))
        torch.testing.assert_close(env.last_action, torch.tensor([[0.0], [0.0], [0.25]]))

    def test_finite_horizon_marks_budget_as_terminal(self):
        env = make_env(horizon=1, finite=True)
        _, reward, terminated, truncated, _ = env.step(torch.zeros((3, 1)))
        torch.testing.assert_close(terminated, torch.ones(3, dtype=torch.bool))
        torch.testing.assert_close(truncated, torch.zeros(3, dtype=torch.bool))
        torch.testing.assert_close(reward, torch.full((3,), 8.0))

    def test_subset_reset_replaces_only_selected_state_and_episode_sums(self):
        env = make_env(horizon=9, dtype=torch.float64)
        actions = torch.full((3, 1), 0.25, dtype=env.dtype)
        before, _, _, _, _ = env.step(actions)
        state = FlightState.zeros(1, dtype=env.dtype)
        state.position_ned[:, 0] = 9.0

        obs, extras = env.reset(env_ids=torch.tensor([False, True, False]), state=state)
        torch.testing.assert_close(obs["actor"][[0, 2]], before["actor"][[0, 2]])
        torch.testing.assert_close(obs["actor"][1], torch.tensor([18.0, 0.0], dtype=env.dtype))
        torch.testing.assert_close(obs["critic"][:, -1], torch.tensor([1.0, 2.0, 1.0], dtype=env.dtype))
        torch.testing.assert_close(env.sim.physics_steps, torch.tensor([2, 0, 2]))
        torch.testing.assert_close(env.episode_length_buf, torch.tensor([1, 0, 1]))
        torch.testing.assert_close(
            extras["log"]["/episode/reward/step"], torch.tensor([3.0], dtype=env.dtype)
        )
        _, extras = env.reset()
        torch.testing.assert_close(
            extras["log"]["/episode/reward/step"], torch.tensor([3.0, 0.0, 3.0], dtype=env.dtype)
        )

    def test_faults_are_isolated_and_final_observations_are_finite(self):
        env = make_env(horizon=9, fault_obs=True)
        obs, _, terminated, truncated, extras = env.step(
            torch.tensor([[torch.inf], [-1.0], [0.25]])
        )
        torch.testing.assert_close(terminated, torch.tensor([True, True, False]))
        torch.testing.assert_close(truncated, torch.zeros(3, dtype=torch.bool))
        torch.testing.assert_close(
            extras["fault_codes"] != 0, torch.tensor([True, False, False])
        )
        torch.testing.assert_close(
            extras["termination_terms"]["observation_fault"],
            torch.tensor([False, True, False]),
        )
        self.assertTrue(torch.isfinite(extras["final_obs"]["actor"]).all())
        self.assertTrue(torch.isfinite(obs["actor"]).all())
        torch.testing.assert_close(env.sim.fault_codes, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(env.sim.physics_steps, torch.tensor([0, 0, 2]))

    def test_invalid_action_metadata_leaves_the_batch_untouched(self):
        env = make_env()
        for invalid in (torch.zeros((2, 1)), torch.zeros((3, 1), dtype=torch.float64)):
            with self.assertRaises(ValueError):
                env.step(invalid)
        torch.testing.assert_close(env.sim.physics_steps, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(env.runtime.episodes, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(env.episode_length_buf, torch.zeros(3, dtype=torch.long))


class RslRlVecEnvTests(unittest.TestCase):
    def test_vecenv_maps_masks_groups_and_runner_episode_buffer(self):
        env = make_env()
        adapter = RslRlVecEnvWrapper(env)
        self.assertIsInstance(adapter, VecEnv)
        self.assertEqual(adapter.num_envs, 3)
        self.assertEqual(adapter.num_actions, 1)
        self.assertEqual(adapter.max_episode_length, 2)
        torch.testing.assert_close(env.runtime.episodes, torch.zeros(3, dtype=torch.long))
        adapter.episode_length_buf = torch.tensor([1, 1, 0])

        obs, reward, done, extras = adapter.step(torch.tensor([[1.0], [-1.0], [0.25]]))
        self.assertEqual(obs.batch_size, torch.Size([3]))
        self.assertEqual(obs.device, adapter.device)
        self.assertEqual(tuple(obs["actor"].shape), (3, 2))
        self.assertEqual(tuple(obs["critic"].shape), (3, 14))
        self.assertEqual(tuple(reward.shape), (3,))
        torch.testing.assert_close(done, torch.tensor([1, 1, 0]))
        torch.testing.assert_close(extras["time_outs"], torch.tensor([False, True, False]))
        torch.testing.assert_close(
            extras["final_obs"]["actor"][1], torch.tensor([-0.04, -0.2])
        )
        torch.testing.assert_close(adapter.episode_length_buf, torch.tensor([0, 0, 1]))

    def test_rollout_storage_copies_held_observations_after_step(self):
        adapter = RslRlVecEnvWrapper(make_env())
        actions = torch.full((3, 1), 0.25)
        prior, _, _, first_extras = adapter.step(actions)
        prior_expected = prior.clone()
        first_final = first_extras["final_obs"].clone()
        storage = RolloutStorage("rl", 3, 1, prior, [1])
        transition = RolloutStorage.Transition()
        transition.observations = prior
        transition.actions = actions
        transition.values = torch.zeros((3, 1))
        transition.actions_log_prob = torch.zeros(3)
        transition.distribution_params = (torch.zeros_like(actions), torch.ones_like(actions))

        with torch.inference_mode():
            _, transition.rewards, transition.dones, _ = adapter.step(actions)
            storage.add_transition(transition)
        adapter.reset()
        for key in ("actor", "critic"):
            torch.testing.assert_close(prior[key], prior_expected[key])
            torch.testing.assert_close(storage.observations[0][key], prior_expected[key])
            torch.testing.assert_close(first_extras["final_obs"][key], first_final[key])


class ActionManagerTests(unittest.TestCase):
    def test_named_vector_mapping_holds_fixed_controls_and_resets_history(self):
        env = make_env(
            horizon=9,
            control_layout={"forward_force": 1, "trim": 2, "aux": 2},
            actions={
                "aux": ActionTermCfg(scale=(2.0, -2.0), offset=(0.1, 0.0), clip=(-1.0, 1.0)),
                "forward_force": ActionTermCfg(scale=2.0, offset=0.1),
            },
            fixed_controls={"trim": (0.5, -0.5)},
        )
        adapter = RslRlVecEnvWrapper(env)
        self.assertEqual(adapter.num_actions, 3)
        action = torch.tensor([[2.0, 0.25, 0.1], [0.0, 0.0, -0.1], [0.5, 1.0, 0.0]])
        _, _, _, extras = adapter.step(action)
        controls = torch.tensor([
            [0.3, 0.5, -0.5, 1.0, -0.5],
            [-0.1, 0.5, -0.5, 0.1, 0.0],
            [0.1, 0.5, -0.5, 1.0, -1.0],
        ])
        torch.testing.assert_close(extras["raw_actions"], action)
        torch.testing.assert_close(extras["processed_actions"], controls)
        torch.testing.assert_close(forward_speed(env).flatten(), controls[:, 0] * 0.2)

        adapter.step(torch.zeros_like(action))
        torch.testing.assert_close(env.action_manager.prev_action, action)
        env.reset(env_ids=torch.tensor([1]))
        torch.testing.assert_close(
            env.action_manager.prev_action, action.index_fill(0, torch.tensor([1]), 0.0)
        )
        torch.testing.assert_close(extras["processed_actions"], controls)

    def test_invalid_named_mappings_are_rejected(self):
        valid = ActionTermCfg()
        for actions, fixed in (
            ({}, {}),
            ({"wrong": valid}, {}),
            ({"forward_force": valid}, {"forward_force": 0.0}),
            ({"forward_force": ActionTermCfg(scale=(1.0, 2.0))}, {}),
            ({"forward_force": ActionTermCfg(clip=(1.0, -1.0))}, {}),
        ):
            with self.subTest(actions=actions, fixed=fixed), self.assertRaises(ValueError):
                make_env(actions=actions, fixed_controls=fixed)

    def test_nonfinite_action_survives_mapping_and_clipping(self):
        env = make_env(
            actions={"forward_force": ActionTermCfg(scale=0.0, clip=(0.0, 1.0))}
        )
        _, _, terminated, _, extras = env.step(torch.tensor([[0.0], [torch.inf], [0.0]]))
        bad = torch.tensor([False, True, False])
        torch.testing.assert_close(terminated, bad)
        torch.testing.assert_close(extras["fault_codes"] != 0, bad)
        torch.testing.assert_close(extras["processed_actions"].isinf().flatten(), bad)
        torch.testing.assert_close(env.sim.physics_steps, torch.tensor([2, 0, 2]))


def randomize_north(context):
    context.state.position_ned[:, :1].add_(context.uniform(1) * 4.0 - 2.0)


class ResetEventTests(unittest.TestCase):
    def test_random_reset_replays_across_row_order_and_automatic_reset(self):
        reset_events = {"north": EventTermCfg(func=randomize_north, stream=17)}
        manual = make_env(reset_events=reset_events)
        automatic = make_env(reset_events=reset_events)
        initial = manual.get_observations()["actor"]
        torch.testing.assert_close(initial, automatic.get_observations()["actor"])

        first, _ = manual.reset(env_ids=torch.tensor([2, 0]))
        second, _ = automatic.reset(env_ids=torch.tensor([0, 2]))
        torch.testing.assert_close(first["actor"], second["actor"])
        torch.testing.assert_close(first["actor"][1], initial[1])
        self.assertFalse(torch.equal(first["actor"][0], initial[0]))
        torch.testing.assert_close(manual.runtime.episodes, torch.tensor([1, 0, 1]))

        expected, _ = manual.reset(env_ids=torch.tensor([1]))
        automatic.episode_length_buf[1] = 1
        obs, _, _, truncated, extras = automatic.step(torch.zeros((3, 1)))
        torch.testing.assert_close(truncated, torch.tensor([False, True, False]))
        torch.testing.assert_close(obs["actor"], expected["actor"])
        torch.testing.assert_close(extras["final_obs"]["actor"][1], initial[1])
        torch.testing.assert_close(automatic.runtime.episodes, torch.ones(3, dtype=torch.long))

    def test_explicit_state_overrides_events_and_defaults_are_owned(self):
        env = make_env(reset_events={
            "north": EventTermCfg(func=randomize_north, stream=17),
        })
        state = env.sim.read_initial_state(torch.tensor([1]))
        state.position_ned[0, 0] = 9.0
        obs, _ = env.reset(env_ids=torch.tensor([1]), state=state)
        torch.testing.assert_close(obs["actor"][1], torch.tensor([18.0, 0.0]))
        torch.testing.assert_close(env.sim.read_initial_state().position_ned, torch.zeros((3, 3)))

    def test_invalid_candidate_leaves_episode_and_simulation_unchanged(self):
        def invalidate_after_construction(context):
            context.state.position_ned[:, :1].masked_fill_(
                context.episode[:, None] > 0, torch.nan
            )

        env = make_env(reset_events={
            "invalid": EventTermCfg(func=invalidate_after_construction, stream=17),
        })
        obs, _, _, _, _ = env.step(torch.full((3, 1), 0.25))
        before = env.read_state().data
        with self.assertRaises(ValueError):
            env.reset(env_ids=torch.tensor([2]))
        torch.testing.assert_close(env.runtime.episodes, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(env.episode_length_buf, torch.ones(3, dtype=torch.long))
        torch.testing.assert_close(env.read_state().data, before)
        torch.testing.assert_close(env.get_observations()["actor"], obs["actor"])


class ObservationHistoryTests(unittest.TestCase):
    def test_delay_history_order_wraparound_and_cached_reads(self):
        group = ObservationGroupCfg(terms={
            "speed": ObservationTermCfg(func=forward_speed, history_length=3, delay_steps=1),
            "ticks": ObservationTermCfg(
                func=lambda env: env.sim.physics_steps[:, None].to(env.dtype), history_length=2,
            ),
        })
        env = make_env(horizon=9, actor_group=group)
        actions = torch.tensor([[0.1], [0.125], [-0.15]])
        dv = actions * 0.2
        initial = env.get_observations()["actor"]
        torch.testing.assert_close(initial, torch.zeros((3, 5)))
        env.step(actions)
        second, _, _, _, _ = env.step(actions)
        expected_second = torch.cat(
            (torch.zeros((3, 2)), dv, torch.tensor([[2.0, 4.0]]).expand(3, -1)), dim=1
        )
        for _ in range(2):
            torch.testing.assert_close(env.get_observations()["actor"], expected_second)
        env.step(actions)
        fourth, _, _, _, _ = env.step(actions)
        expected_fourth = torch.cat(
            (dv, 2 * dv, 3 * dv, torch.tensor([[6.0, 8.0]]).expand(3, -1)), dim=1
        )
        torch.testing.assert_close(fourth["actor"], expected_fourth)
        torch.testing.assert_close(second["actor"], expected_second)
        torch.testing.assert_close(initial, torch.zeros((3, 5)))

    def test_partial_and_automatic_reset_backfill_only_the_reset_rows(self):
        group = ObservationGroupCfg(terms={
            "speed": ObservationTermCfg(func=forward_speed, history_length=3),
        })
        env = make_env(horizon=9, actor_group=group)
        actions = torch.full((3, 1), 0.1)
        env.step(actions)
        env.step(actions)
        state = FlightState.zeros(1)
        state.velocity_body[:, 0] = 0.08
        obs, _ = env.reset(env_ids=torch.tensor([1]), state=state)
        history = torch.tensor([[0.0, 0.02, 0.04], [0.08, 0.08, 0.08], [0.0, 0.02, 0.04]])
        torch.testing.assert_close(obs["actor"], history)

        env.episode_length_buf[0] = 8
        result, _, _, truncated, extras = env.step(actions)
        torch.testing.assert_close(truncated, torch.tensor([True, False, False]))
        final = torch.tensor([[0.02, 0.04, 0.06], [0.08, 0.08, 0.10], [0.02, 0.04, 0.06]])
        torch.testing.assert_close(extras["final_obs"]["actor"], final)
        torch.testing.assert_close(result["actor"], final.index_fill(0, torch.tensor([0]), 0.0))
        env.step(actions)
        torch.testing.assert_close(obs["actor"], history)
        torch.testing.assert_close(extras["final_obs"]["actor"], final)

    def test_invalid_current_measurement_terminates_even_with_delay(self):
        def measure(env):
            return forward_speed(env).masked_fill(env.last_action < -0.5, torch.inf)

        group = ObservationGroupCfg(terms={
            "speed": ObservationTermCfg(func=measure, delay_steps=2),
        })
        env = make_env(horizon=9, actor_group=group)
        _, _, terminated, _, extras = env.step(torch.tensor([[0.0], [-1.0], [0.0]]))
        bad = torch.tensor([False, True, False])
        torch.testing.assert_close(terminated, bad)
        torch.testing.assert_close(extras["termination_terms"]["observation_fault"], bad)
        torch.testing.assert_close(extras["final_obs"]["actor"], torch.zeros((3, 1)))


class ObservationNoiseTests(unittest.TestCase):
    def test_noise_uses_physics_tick_and_episode_independent_of_reset_order(self):
        group = ObservationGroupCfg(
            terms={
                "uniform": ObservationTermCfg(
                    func=lambda env: env.read_state().velocity_body[:, :2],
                    noise=UniformNoiseCfg(stream=17, low=(1.0, -2.0), high=(1.0, 3.0)),
                ),
                "gaussian": ObservationTermCfg(
                    func=forward_speed, noise=GaussianNoiseCfg(stream=23, mean=0.2, std=0.4)
                ),
            },
            enable_corruption=True,
        )
        first = make_env(horizon=9, actor_group=group)
        second = make_env(horizon=9, actor_group=group)
        first.episode_length_buf[:] = 3
        zeros = torch.zeros((3, 1))
        obs, _, _, _, _ = first.step(zeros)
        other, _, _, _, _ = second.step(zeros)
        torch.testing.assert_close(obs["actor"], other["actor"])

        tick, episode = first.sim.physics_steps, first.runtime.episodes
        random = first.runtime.random
        uniform = random.uniform(tick, 2, stream=17, episode=episode)
        normal = random.normal(tick, 1, stream=23, episode=episode)
        expected = torch.cat(
            (torch.tensor([1.0, -2.0]) + torch.tensor([0.0, 5.0]) * uniform, 0.2 + 0.4 * normal),
            dim=1,
        )
        torch.testing.assert_close(obs["actor"], expected)

        reset, _ = first.reset(env_ids=torch.tensor([0, 2]))
        other_reset, _ = second.reset(env_ids=torch.tensor([2, 0]))
        torch.testing.assert_close(reset["actor"], other_reset["actor"])
        torch.testing.assert_close(reset["actor"][1], expected[1])
        torch.testing.assert_close(first.sim.physics_steps, torch.tensor([0, 2, 0]))
        torch.testing.assert_close(first.runtime.episodes, torch.tensor([1, 0, 1]))

    def test_group_controls_noise_and_noise_precedes_clip_and_scale(self):
        terms = {
            "speed": ObservationTermCfg(
                func=forward_speed, noise=UniformNoiseCfg(stream=9, low=2.0, high=2.0),
                clip=(-1.0, 1.0), scale=0.5,
            )
        }
        train = make_env(actor_group=ObservationGroupCfg(terms=terms, enable_corruption=True))
        evaluate = make_env(actor_group=ObservationGroupCfg(terms=terms))
        torch.testing.assert_close(train.get_observations()["actor"], torch.full((3, 1), 0.5))
        torch.testing.assert_close(evaluate.get_observations()["actor"], torch.zeros((3, 1)))

    def test_invalid_delay_history_and_noise_config_are_rejected(self):
        invalid_configs = (
            {"history_length": -1},
            {"delay_steps": True},
            {"noise": GaussianNoiseCfg(stream=0, std=-0.1)},
            {"noise": UniformNoiseCfg(stream=0, low=2.0, high=1.0)},
            {"noise": UniformNoiseCfg(stream=0, low=(-1.0, -1.0))},
        )
        for options in invalid_configs:
            group = ObservationGroupCfg(
                terms={"speed": ObservationTermCfg(func=forward_speed, **options)},
                enable_corruption=True,
            )
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_env(actor_group=group)


def make_runner(adapter, *, critic="MLPModel", steps=1):
    critic_cfg = {"class_name": critic, "hidden_dims": [8]}
    if critic == "RNNModel":
        critic_cfg.update(rnn_type="gru", rnn_hidden_dim=4)
    return OnPolicyRunner(
        adapter,
        {
            "num_steps_per_env": steps,
            "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [8],
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.1},
            },
            "critic": critic_cfg,
            "algorithm": {
                "class_name": "jsblab.rl:FinalObservationPPO",
                "gamma": 0.5,
                "schedule": "fixed",
                "num_learning_epochs": 1,
                "num_mini_batches": 1,
            },
        },
    )


class ForwardSpeedCritic(MLPModel):
    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        return 5.0 + 10.0 * obs["critic"][:, 3:4]


class PpoAcceptanceTests(unittest.TestCase):
    def test_ppo_targets_distinguish_terminal_timeout_and_continuing_rows(self):
        adapter = RslRlVecEnvWrapper(make_env())
        adapter.episode_length_buf = torch.tensor([1, 1, 0])
        observations = adapter.get_observations()
        ppo = make_runner(adapter).alg
        self.assertIsInstance(ppo, FinalObservationPPO)
        ppo.critic = ForwardSpeedCritic(
            observations, {"critic": ["critic"]}, "critic", 1, hidden_dims=[8]
        )
        with torch.inference_mode():
            ppo.act(observations)
            obs, reward, dones, extras = adapter.step(torch.tensor([[1.0], [-1.0], [0.25]]))
            metrics = ppo.process_env_step(obs, reward, dones, extras)
            ppo.compute_returns(obs)

        torch.testing.assert_close(ppo.storage.values[0, :, 0], torch.full((3,), 5.0))
        torch.testing.assert_close(metrics["Training/mean_reward"], torch.tensor([8.08, 2.92, 3.02]))
        torch.testing.assert_close(ppo.storage.rewards[0, :, 0], torch.tensor([8.08, 4.42, 3.02]))
        torch.testing.assert_close(ppo.storage.returns[0, :, 0], torch.tensor([8.08, 4.42, 5.77]))
        torch.testing.assert_close(extras["time_outs"], torch.tensor([False, True, False]))

    def test_timeout_requires_final_observations(self):
        adapter = RslRlVecEnvWrapper(make_env())
        ppo = make_runner(adapter).alg
        obs = adapter.get_observations()
        with self.assertRaisesRegex(ValueError, "final_obs"):
            ppo.process_env_step(
                obs, torch.zeros(3), torch.tensor([1, 0, 0]),
                {"time_outs": torch.tensor([True, False, False])},
            )
        self.assertEqual(ppo.storage.step, 0)

    def test_timeout_does_not_advance_the_continuing_critic_hidden_state(self):
        adapter = RslRlVecEnvWrapper(make_env())
        adapter.episode_length_buf = torch.tensor([0, 1, 0])
        ppo = make_runner(adapter, critic="RNNModel").alg
        self.assertIsInstance(ppo.critic, RNNModel)
        with torch.inference_mode():
            ppo.act(adapter.get_observations())
            hidden_state = ppo.critic.get_hidden_state()
            assert isinstance(hidden_state, torch.Tensor)
            before = hidden_state.clone()
            obs, reward, dones, extras = adapter.step(torch.full((3, 1), 0.25))
            ppo.process_env_step(obs, reward, dones, extras)

        expected = before.clone()
        expected[:, 1] = 0.0
        torch.testing.assert_close(ppo.critic.get_hidden_state(), expected)

    def test_runner_executes_one_synthetic_ppo_update(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            runner = make_runner(RslRlVecEnvWrapper(make_env()), steps=3)
            actor = runner.alg.get_policy()
            before = [parameter.detach().clone() for parameter in actor.parameters()]
            runner.learn(num_learning_iterations=1)

        self.assertEqual(runner.current_learning_iteration, 0)
        self.assertTrue(any(
            not torch.equal(old, new) for old, new in zip(before, actor.parameters(), strict=True)
        ))
        self.assertTrue(all(bool(torch.isfinite(parameter).all()) for parameter in actor.parameters()))


if __name__ == "__main__":
    print(
        f"Python {python_version()} | Torch {torch.__version__} | rsl-rl {version('rsl-rl-lib')} | "
        f"TensorDict {version('tensordict')} | jsbsim-torch {version('jsbsim-torch')}",
        flush=True,
    )
    unittest.main()
