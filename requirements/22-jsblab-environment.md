# Batched flight task environment

CHG-060 supersedes the earlier reduced environment interfaces with the copied
mjlab configuration and manager APIs. See [contract 25](25-copied-mjlab-flight-adaptation.md)
and the [current test guide](../packages/jsblab/tests/README.md) for binding and
execution commands. Source-copy notes and evidence below describe the older
revision; they do not establish current-port acceptance. Traceability:
SCP-008/012/023, TST-233/339–346/359–363.

CHG-038 implements the native environment loop and VecEnv adapter for generic
flight models. This contract covers parts of ENV-001–007/011, RL-001/003–005/011,
SCP-006/008–014/020, SIM-001/004–008, ARC-004–007/011, and VAL-003/009.
Implementation and verification status are tracked in the
[implementation ledger](implementation-status.md).

## Port source

The initial module files were copied from the clean local `thirdparty/mjlab`
checkout at commit `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Each package copy
was compared byte-for-byte with its original before applying the flight-specific
edits. Paths are relative to `src/mjlab/` in that checkout. The same relative
paths exist under `packages/jsblab/src/jsblab/`.

| Copied path | Source Git blob | Adaptation |
| --- | --- | --- |
| `envs/manager_based_rl_env.py` | `065dcd80a759476190d1b6e39600da0008aa8c23` | Retain the manager and episode lifecycle, using the backend control step, fault codes, and row resets. Save observations before auto-reset and update only the reset rows. |
| `envs/types.py` | `7d49acdd254040e71ddce100774b327f1a92fc67` | Use flat named Torch observation groups and type transition diagnostics. |
| `managers/manager_base.py` | `364bd45723a2a1ba6b8c98be80af8368a6ec4a31` | Retain class-term construction and optional reset hooks, with device, dtype, and shape checks for flight terms. |
| `managers/observation_manager.py` | `dd9d9b0c6d2be11d4286937453cc6c1967c54cb7` | Retain ordered groups, concatenation, clipping and scaling. Each step produces a snapshot and a row-level numerical fault mask. |
| `managers/reward_manager.py` | `955e3ba5bb5f19e1fd4278dcf9efd66d35a2f37a` | Retain weighted aggregation and per-environment sums. Choose time scaling per term and return the contributions used in the total. |
| `managers/termination_manager.py` | `cdd82e07c7326f54e00b566e58c12374f5f1422c` | Retain the terminated/truncated OR reduction and named term masks. Apply task horizon and numerical fault rules in the environment. |
| `rl/vecenv_wrapper.py` | `7a2a0251f90e29c81967f1f1c2702a3201189ba6` | Retain TensorDict conversion and the episode-buffer bridge. Send final observations and native timeout flags through the VecEnv extras. |

The copied Apache 2.0 license (blob `7eb574f4190aee92dd0e792e879e11bb99c5e5a5`)
is included as `packages/jsblab/LICENSE.jsblab` (formerly `LICENSE.mjlab`). Source headers identify the
modified files. The copied modules use standard-library dataclasses and Torch.
The adapter uses the workspace's existing rsl-rl and TensorDict dependencies.
The Torch backend owns flight dynamics, named control bindings, and reset and
random-stream state. This stage uses stateless observation evaluation and an
optional reset hook for term-local state. Scene/entities, sensor history and
noise, command/event/curriculum managers, complete aircraft tasks, and PPO
training have their own follow-on work. [Recorded mjlab snapshot](https://github.com/mujocolab/mjlab/tree/447b0edb93844cc6ea25ff1a0aab8dd8ee173730).

## Native contract

- Construct `ManagerBasedRlEnv(cfg, runtime)` with a dedicated
  `ConfiguredSimulation`. The runtime's `controls.specification` defines the
  ordered names and widths, and the configured model defines their units.
  A task can also supply the named action mapping and reset events defined in
  [the milestone contract](23-generic-milestone.md#generic-action-and-reset-interfaces). A
  native action is a tensor of shape `[N,A]` with the runtime's device and dtype.
  `clip_actions` optionally clips finite components to a symmetric range.
  Invalid shape/device/dtype raises before advancement. Nonfinite rows reach
  the backend's control-fault path. Step extras include the incoming action and
  the processed command. Actual actuator state comes from the backend model.
- Each control step calls the runtime once. It holds the input for its configured
  number of physics substeps. Advance the episode counters, compute observations
  and task conditions, combine them with numerical faults and the episode budget,
  and compute rewards. Rewards may read `reset_terminated` and
  `reset_time_outs` for the transition being scored.
- Callbacks receive the environment and configured keyword arguments. Callable
  classes are constructed with `cfg` and `env` and may implement
  `reset(env_ids=...)`. Observation callbacks should be read-only, row-local,
  and return stable-width `[N,D]` tensors in the runtime's dtype and device.
  Groups concatenate terms in insertion order. Task definitions own units,
  feature order, scaling, and actor/critic mappings. Nonfinite features are
  replaced with zeros and set the affected row's observation fault.
  [Observation history, delay, and noise](23-generic-milestone.md#observation-history-delay-and-noise).
- Reward terms return `[N]`. Each term can multiply its weighted value by
  `step_dt` or use it directly for per-step and one-shot rewards. The latter
  use `scale_by_dt=False`. Nonfinite terms contribute zero. Per-step
  contributions and episode sums are available as tensors.
- Termination terms return boolean `[N]`. The episode budget is a truncation by
  default and a terminal event when `is_finite_horizon=True`. Backend and
  observation faults terminate. When both flags would apply, termination takes
  priority. The named reasons retain all triggered conditions.
- The environment saves full-batch `final_obs` and fault codes before reset.
  Completed rows reset during the same step and receive reset observations in
  the primary return. Continuing rows keep their transition observations.
  `reset(env_ids=..., state=...)` accepts device-local integer indices or a
  boolean mask and optional row-ordered `FlightState`. Resets clear selected
  clocks, actions, term state, and reward sums while advancing selected runtime
  episode keys. Configure the seed when building the runtime. Construction
  initializes observations with the original episode keys.
- Each step allocates new observation snapshots. Retained return values stay
  stable across later steps/resets. Treat returned observation tensors as
  read-only. `get_observations()` reads the cached current snapshot without
  advancing the simulation or reevaluating terms.

## VecEnv contract

The adapter exposes flat named float32 observation groups as a TensorDict,
combines both end masks into an int64 `done` vector, and passes the native
truncation flags as `time_outs`. The adapter also exposes the final TensorDict
and the runner's writable episode counters. The reviewed workspace records
rsl-rl-lib 6.1.0 and TensorDict 0.15.7 in `uv.lock`. These versions identify
the interface used in the acceptance script. The adapter declares no new
dependency restriction.

In rsl-rl 6.1.0, stock PPO uses the value saved before `env.step` for timeout
bootstrapping. `FinalObservationPPO` supplies the final-observation value
through rsl-rl's rollout hook. [The milestone contract](23-generic-milestone.md#ppo-timeout-value-target)
defines the value target and executable checks. [rsl-rl 6.1.0 PPO source](https://github.com/leggedrobotics/rsl_rl/blob/v6.1.0/rsl_rl/algorithms/ppo.py).

## User-run verification

TST-339 checks five native cases. TST-340 checks public VecEnv mapping and
storage of retained observations. The independent dynamics expectation is
constant acceleration `a = force / 1 kg` with `v = a * 0.2 s` and
`x = a * (0.2 s)^2 / 2` along the north/body-x axis. The test also checks mixed
termination/truncation, pre-reset versus post-reset state, selective row
and term reset, invalid inputs, and time-scaled versus discrete rewards.

Run from the jsblab Git checkout or one of its subdirectories with the locked
uv environment installed. The command resolves the Git root before opening
the test script and writes the log to `outputs/jsblab-env-cpu.log` at that root.
Estimate 5–30 seconds on CPU, up to 1 GiB RAM, and no GPU. Acceptance requires
seven completed tests with zero failures, errors, or skips. Archive the log along
with the checkout identity and actual dependency versions when reporting the results.

```sh
(
  set -eo pipefail
  repo_root=$(git rev-parse --show-toplevel)
  cd "$repo_root"
  mkdir -p outputs
  uv run --locked --no-sync --package jsblab packages/jsblab/tests/test_env.py -v \
    BatchedEnvTests RslRlVecEnvTests \
    2>&1 | tee outputs/jsblab-env-cpu.log
)
```

CHG-039 records the initial command failure from `thirdparty/` during
unittest discovery. Discovery stopped before importing the test module.
See the [original traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log).

TST-228 is a manual review of the source-copy provenance, Apache notices,
package metadata, and requirement mapping.
