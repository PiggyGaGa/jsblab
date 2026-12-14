"""TST-360/361 and retained TST-345/346: copied managers on a flight runtime."""

import unittest

import torch
from jsblab.entity import EntityCfg
from jsblab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from jsblab.envs.mdp.flight_actions import NamedControlActionCfg
from jsblab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from jsblab.rl import FinalObservationPPO, RslRlVecEnvWrapper
from jsblab.scene import SceneCfg
from jsblab.sim import SimulationCfg
from jsblab.utils.buffers import CircularBuffer
from jsblab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg
from jsbsim_torch import SimulationConfig
from jsbsim_torch.models import build_simulation
from rsl_rl.models import MLPModel, RNNModel
from rsl_rl.runners import OnPolicyRunner


def north_position(env):
    return env.read_state().position_ned[:, :1]


def forward_speed(env):
    return env.read_state().velocity_body[:, :1]


def make_env(
    *,
    horizon=2,
    finite=False,
    dtype=torch.float32,
    actor_group=None,
    events=None,
    auto_reset=True,
    terminate=True,
    scale_rewards_by_dt=False,
    commands=None,
    rewards=None,
):
    runtime = build_simulation(
        {
            "format": "generic-flight-model/v1",
            "model_id": "ported-manager-point-mass",
            "units": "SI",
            "controls": {"forward_force": 1},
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
    actor = actor_group or ObservationGroupCfg(
        terms={
            "north": ObservationTermCfg(func=north_position, scale=2.0),
            "speed": ObservationTermCfg(func=forward_speed),
        }
    )
    cfg = ManagerBasedRlEnvCfg(
        decimation=2,
        scene=SceneCfg(num_envs=3, entities={"aircraft": EntityCfg()}),
        sim=SimulationCfg(
            dt=0.1, dtype="float64" if dtype == torch.float64 else "float32"
        ),
        episode_length_s=horizon * 0.2,
        is_finite_horizon=finite,
        auto_reset=auto_reset,
        observations={
            "actor": actor,
            "critic": ObservationGroupCfg(
                terms={
                    "state": ObservationTermCfg(func=lambda env: env.read_state().data)
                }
            ),
        },
        actions={
            "force": NamedControlActionCfg(
                entity_name="aircraft",
                control_names=("forward_force",),
                clip={".*": (-1.0, 1.0)},
            )
        },
        rewards={
            "speed": RewardTermCfg(
                func=lambda env: forward_speed(env)[:, 0] * env.step_dt, weight=2.0
            ),
            "step": RewardTermCfg(
                func=lambda env: torch.ones(
                    env.num_envs, device=env.device, dtype=env.dtype
                ),
                weight=3.0,
            ),
            "finish": RewardTermCfg(
                func=lambda env: env.reset_terminated.to(env.dtype), weight=5.0
            ),
        }
        if rewards is None
        else rewards,
        scale_rewards_by_dt=scale_rewards_by_dt,
        events={} if events is None else events,
        commands={} if commands is None else commands,
        terminations={
            "too_fast": TerminationTermCfg(
                func=lambda env: forward_speed(env)[:, 0] > 0.15
            )
        }
        if terminate
        else {},
    )
    env = ManagerBasedRlEnv(cfg, device="cpu", runtime=runtime)
    env.reset()
    return env


class BatchedEnvTests(unittest.TestCase):
    def test_ballistic_control_clock_final_observations_and_snapshot_ownership(self):
        env = make_env()
        prior = env.get_observations()
        env.episode_length_buf.copy_(torch.tensor([1, 1, 0]))
        obs, reward, terminal, timeout, extras = env.step(
            torch.tensor([[1.0], [-1.0], [0.25]])
        )
        torch.testing.assert_close(terminal, torch.tensor([True, False, False]))
        torch.testing.assert_close(timeout, torch.tensor([False, True, False]))
        torch.testing.assert_close(
            extras["final_obs"]["actor"],
            torch.tensor([[0.04, 0.2], [-0.04, -0.2], [0.01, 0.05]]),
        )
        torch.testing.assert_close(reward, torch.tensor([8.08, 2.92, 3.02]))
        torch.testing.assert_close(prior["actor"], torch.zeros(3, 2))
        self.assertEqual(env.sim.physics_steps.tolist(), [0, 0, 2])
        self.assertEqual(env.runtime.episodes.tolist(), [1, 1, 0])
        saved = extras["final_obs"]["actor"].clone()
        env.step(torch.zeros(3, 1))
        torch.testing.assert_close(extras["final_obs"]["actor"], saved)

    def test_manual_reset_and_auto_reset_false(self):
        env = make_env(horizon=1, auto_reset=False, terminate=False)
        env.step(torch.ones(3, 1))
        with self.assertRaises(RuntimeError):
            env.step(torch.ones(3, 1))
        env.reset(env_ids=torch.tensor([1]))
        self.assertEqual(env.sim.physics_steps.tolist(), [2, 0, 2])
        with self.assertRaises(RuntimeError):
            env.step(torch.ones(3, 1))
        env.reset(env_ids=torch.tensor([0, 2]))
        env.step(torch.zeros(3, 1))

    def test_nonfinite_control_is_reported_before_row_reset(self):
        env = make_env(horizon=100, terminate=False)
        obs, _, terminal, _, extras = env.step(
            torch.tensor([[float("nan")], [0.0], [0.25]])
        )
        self.assertEqual(terminal.tolist(), [True, False, False])
        self.assertNotEqual(extras["fault_codes"][0].item(), 0)
        self.assertEqual(extras["fault_codes"][1:].tolist(), [0, 0])
        self.assertTrue(bool(torch.isfinite(obs["actor"]).all()))
        self.assertEqual(env.runtime.episodes.tolist(), [1, 0, 0])

    def test_finite_horizon_and_float64_adapter_boundary(self):
        env = make_env(horizon=1, finite=True, terminate=False)
        _, _, terminal, timeout, _ = env.step(torch.zeros(3, 1))
        self.assertTrue(bool(terminal.all()))
        self.assertFalse(bool(timeout.any()))
        adapter = RslRlVecEnvWrapper(make_env(horizon=1, finite=True, terminate=False))
        _, _, done, extras = adapter.step(torch.zeros(3, 1))
        self.assertTrue(bool(done.all()))
        self.assertFalse(bool(extras["time_outs"].any()))
        with self.assertRaises(ValueError):
            RslRlVecEnvWrapper(make_env(dtype=torch.float64))

    def test_reset_events_are_keyed_and_invalid_candidate_preserves_backend(self):
        def randomize(env, ids):
            env.reset_state.position_ned[:, :1] = env.reset_uniform(1, stream=17)

        events = {"north": EventTermCfg(func=randomize, mode="reset")}
        left, right = make_env(events=events), make_env(events=events)
        left.reset(env_ids=torch.tensor([2, 0]))
        right.reset(env_ids=torch.tensor([0, 2]))
        torch.testing.assert_close(left.read_state().data, right.read_state().data)

        def invalidate(env, ids):
            if env._initialized:
                env.reset_state.quaternion[:] = 0

        invalid = make_env(events={"bad": EventTermCfg(func=invalidate, mode="reset")})
        before, episodes = invalid.read_state().data, invalid.runtime.episodes
        with self.assertRaises(ValueError):
            invalid.reset(env_ids=torch.tensor([0]))
        torch.testing.assert_close(invalid.read_state().data, before)
        torch.testing.assert_close(invalid.runtime.episodes, episodes)

    def test_explicit_reset_state_uses_options_and_is_owned(self):
        def randomize(env, ids):
            env.reset_state.position_ned[:, :1] = env.reset_uniform(1, stream=17)

        env = make_env(events={"north": EventTermCfg(func=randomize, mode="reset")})
        before = env.read_state().data
        ids = torch.tensor([0])
        candidate = env.sim.read_initial_state(ids)
        candidate.position_ned[:, 0] = 99
        env.reset(env_ids=ids, options={"state": candidate})
        candidate.position_ned[:, 0] = 0
        self.assertEqual(env.read_state().position_ned[0, 0].item(), 99)
        torch.testing.assert_close(env.read_state().data[1:], before[1:])

    def test_copied_global_reward_scaling_queries_and_log_keys(self):
        env = make_env(horizon=100, terminate=False, scale_rewards_by_dt=True)
        _, reward, *_ = env.step(torch.ones(3, 1))
        torch.testing.assert_close(reward, torch.full((3,), 0.616))
        torch.testing.assert_close(
            env.reward_manager.get_term("step"), torch.full((3,), 0.6)
        )
        _, extras = env.reset(env_ids=torch.tensor([0]))
        self.assertIn("Episode_Reward/step", extras["log"])
        self.assertAlmostEqual(extras["log"]["Episode_Reward/step"].item(), 0.03)

    def test_stochastic_event_and_command_timers_are_independent_of_other_resets(self):
        from jsblab.tasks.basic_control.mdp import FlightTrackCommandCfg

        def tick(env, ids):
            env.timer_hits[ids] += 1

        events = {
            "tick": EventTermCfg(
                func=tick, mode="interval", interval_range_s=(0.05, 0.35)
            )
        }
        commands = {"target": FlightTrackCommandCfg(resampling_time_range=(0.1, 0.35))}
        environments = [
            make_env(horizon=100, terminate=False, events=events, commands=commands)
            for _ in range(3)
        ]
        for env in environments:
            env.timer_hits = torch.zeros(3, dtype=torch.long)
        left, right, control = environments
        left.reset(env_ids=torch.tensor([2, 0]))
        right.reset(env_ids=torch.tensor([0, 2]))
        for _ in range(5):
            for env in environments:
                env.step(torch.zeros(3, 1))
        torch.testing.assert_close(left.timer_hits, right.timer_hits)
        self.assertEqual(left.timer_hits[1].item(), control.timer_hits[1].item())
        torch.testing.assert_close(
            left.command_manager.get_term("target").time_left,
            right.command_manager.get_term("target").time_left,
        )
        self.assertEqual(
            left.command_manager.get_term("target").time_left[1].item(),
            control.command_manager.get_term("target").time_left[1].item(),
        )

    def test_rewards_use_previous_command_and_next_observations_use_updated_command(
        self,
    ):
        from jsblab.tasks.basic_control.mdp import FlightTrackCommandCfg

        def target(env):
            return env.command_manager.get_command("target")

        env = make_env(
            horizon=100,
            terminate=False,
            commands={
                "target": FlightTrackCommandCfg(
                    resampling_time_range=(0.2, 0.2), random_turn=True
                )
            },
            actor_group=ObservationGroupCfg(
                terms={"target": ObservationTermCfg(func=target)}
            ),
            rewards={
                "target": RewardTermCfg(func=lambda env: target(env)[:, 1], weight=1.0)
            },
        )
        previous = target(env)[:, 1].clone()
        obs, reward, *_ = env.step(torch.zeros(3, 1))
        torch.testing.assert_close(reward, previous)
        torch.testing.assert_close(obs["actor"][:, 1], target(env)[:, 1])
        self.assertFalse(torch.equal(previous, target(env)[:, 1]))


class ObservationTests(unittest.TestCase):
    def test_copied_buffer_backfill_and_history_are_owned(self):
        buffer = CircularBuffer(3, 2, "cpu")
        buffer.append(torch.tensor([[1.0], [2.0]]))
        saved = buffer.buffer
        buffer.append(torch.tensor([[3.0], [4.0]]))
        buffer.backfill(torch.tensor([[9.0], [8.0]]), torch.tensor([1]))
        torch.testing.assert_close(
            buffer.buffer[:, :, 0], torch.tensor([[1.0, 1.0, 3.0], [8.0, 8.0, 8.0]])
        )
        torch.testing.assert_close(
            saved[:, :, 0], torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        )

    def test_delay_history_and_partial_reset_do_not_advance_other_rows(self):
        group = ObservationGroupCfg(
            terms={
                "speed": ObservationTermCfg(
                    func=forward_speed,
                    history_length=3,
                    delay_min_lag=1,
                    delay_max_lag=1,
                )
            }
        )
        env = make_env(horizon=100, terminate=False, actor_group=group)
        for _ in range(3):
            env.step(torch.ones(3, 1))
        before = env.get_observations()["actor"]
        torch.testing.assert_close(before, torch.tensor([[0.0, 0.2, 0.4]] * 3))
        obs, _ = env.reset(env_ids=torch.tensor([1]))
        torch.testing.assert_close(obs["actor"][[0, 2]], before[[0, 2]])
        torch.testing.assert_close(obs["actor"][1], torch.zeros(3))
        torch.testing.assert_close(env.get_observations()["actor"], obs["actor"])

    def test_corruption_operations_and_keyed_replay(self):
        for noise in (
            UniformNoiseCfg(stream=17, n_min=-0.1, n_max=0.1),
            GaussianNoiseCfg(stream=18, std=0.1),
        ):
            with self.subTest(noise=type(noise).__name__):
                group = ObservationGroupCfg(
                    terms={
                        "speed": ObservationTermCfg(func=forward_speed, noise=noise)
                    },
                    enable_corruption=True,
                )
                left = make_env(horizon=100, terminate=False, actor_group=group)
                right = make_env(horizon=100, terminate=False, actor_group=group)
                torch.testing.assert_close(
                    left.get_observations()["actor"], right.get_observations()["actor"]
                )
                left.reset(env_ids=torch.tensor([2, 0]))
                right.reset(env_ids=torch.tensor([0, 2]))
                torch.testing.assert_close(
                    left.get_observations()["actor"], right.get_observations()["actor"]
                )
                obs, *_ = left.step(torch.zeros(3, 1))
                other, *_ = right.step(torch.zeros(3, 1))
                torch.testing.assert_close(obs["actor"], other["actor"])

    def test_current_observation_fault_cannot_be_hidden_by_clip_or_delay(self):
        def invalid(env):
            return forward_speed(env).masked_fill(env.last_action < -0.5, torch.inf)

        group = ObservationGroupCfg(
            terms={
                "speed": ObservationTermCfg(
                    func=invalid, clip=(-1, 1), delay_min_lag=2, delay_max_lag=2
                )
            }
        )
        env = make_env(horizon=100, terminate=False, actor_group=group)
        _, _, terminal, _, extras = env.step(torch.tensor([[-1.0], [0.0], [0.0]]))
        self.assertEqual(terminal.tolist(), [True, False, False])
        self.assertEqual(
            extras["termination_terms"]["observation_fault"].tolist(),
            [True, False, False],
        )


class RslRlVecEnvTests(unittest.TestCase):
    def test_wrapper_maps_done_timeout_final_observations_and_retained_batches(self):
        adapter = RslRlVecEnvWrapper(make_env())
        adapter.episode_length_buf = torch.tensor([1, 1, 0])
        before = adapter.get_observations().clone()
        obs, _, done, extras = adapter.step(torch.tensor([[1.0], [-1.0], [0.25]]))
        self.assertEqual(done.dtype, torch.long)
        self.assertEqual(done.tolist(), [1, 1, 0])
        self.assertEqual(extras["time_outs"].tolist(), [False, True, False])
        self.assertEqual(extras["final_obs"].batch_size, torch.Size([3]))
        self.assertFalse(torch.equal(obs["actor"][0], extras["final_obs"]["actor"][0]))
        adapter.step(torch.zeros(3, 1))
        torch.testing.assert_close(before["actor"], torch.zeros(3, 2))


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
                "distribution_cfg": {
                    "class_name": "GaussianDistribution",
                    "init_std": 0.1,
                },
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
            obs, reward, dones, extras = adapter.step(
                torch.tensor([[1.0], [-1.0], [0.25]])
            )
            metrics = ppo.process_env_step(obs, reward, dones, extras)
            ppo.compute_returns(obs)

        torch.testing.assert_close(ppo.storage.values[0, :, 0], torch.full((3,), 5.0))
        torch.testing.assert_close(
            metrics["Training/mean_reward"], torch.tensor([8.08, 2.92, 3.02])
        )
        torch.testing.assert_close(
            ppo.storage.rewards[0, :, 0], torch.tensor([8.08, 4.42, 3.02])
        )
        torch.testing.assert_close(
            ppo.storage.returns[0, :, 0], torch.tensor([8.08, 4.42, 5.77])
        )
        torch.testing.assert_close(
            extras["time_outs"], torch.tensor([False, True, False])
        )

    def test_timeout_requires_final_observations(self):
        adapter = RslRlVecEnvWrapper(make_env())
        ppo = make_runner(adapter).alg
        obs = adapter.get_observations()
        with self.assertRaisesRegex(ValueError, "final_obs"):
            ppo.process_env_step(
                obs,
                torch.zeros(3),
                torch.tensor([1, 0, 0]),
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
        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(before, actor.parameters(), strict=True)
            )
        )
        self.assertTrue(
            all(
                bool(torch.isfinite(parameter).all())
                for parameter in actor.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
