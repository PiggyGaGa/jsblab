# Generic foundation and C172 demonstration milestones

SCP-021 and DEC-028 establish the delivery order confirmed by the user.
TST-229 reviews the boundaries and acceptance evidence. Implementation progress
and observed test results are tracked in the [implementation ledger](implementation-status.md).

## Milestone 1 — Generic foundation

| Area | Exit criteria | Acceptance |
| --- | --- | --- |
| Standalone `jsbsim_torch` | Assemble a declared generic model with named inputs and explicit SI state. Advance parallel rows on CPU and CUDA. Support selective reset, independent random streams, fault containment, and supported checkpoints. Run the same library independently of `jsblab` and rsl-rl. | TST-109, TST-301–338 applicable backend subsets. |
| Backend numerical and performance evidence | Record each supported subset and its constraints. Retain reference attribution, perform the shared constant-mass native regression on the current sources, and record a generic throughput baseline with the declared workload. | TST-310, TST-313/334, VAL-001/002/004/011. |
| Generic `jsblab` task infrastructure | Compose named policy inputs, observation groups, rewards, episode endings, and independently randomized resets over any compatible configured simulator. Provide reusable task lifecycle and observation processing for parallel sampling. | TST-103, TST-339–344, ENV-001–011. |
| Reusable rsl-rl boundary | Preserve transition snapshots through rollout storage, distinguish time limits from terminal outcomes, and support correct final-observation value targets for truncated trajectories. Exercise the public runner with a small synthetic update. | TST-340/345/346, within the generic subsets of TST-103/105. |

Use a synthetic model with known expected behavior for the cross-package
checks. Data for a specific aircraft, learning-quality thresholds, and complete
JSBSim compatibility are outside the first milestone's acceptance. Name any
additional reusable module by the missing requirement it serves. Prepare
execution instructions and use user-provided verification evidence.

## Milestone 2 — C172 training and inference

Integrate the C172P model from the recorded JSBSim baseline and build the first
heading and altitude task using the [JSBGym reference contract](12-first-aircraft-and-tasks.md).
Confirm the aircraft's actual model and task dependencies and verify both before
interpreting training results. Train a policy using rsl-rl PPO, save its
checkpoint and configuration, and demonstrate standalone inference and one
policy export with equivalent actions. Record the evaluation conditions and
tracking results. TST-102/105/106/111/112 and VAL-002/005/006 govern this
milestone. The C172 configuration and policy stay in the aircraft/task
integration layer.

### Aircraft asset ownership

`jsblab.asset_zoo` owns the built-in aircraft catalog, its physical XML files,
their references, and the model configuration selected by each task. The
C172P catalog uses `asset_zoo/aircraft/c172p/c172p.xml` and the shared
`asset_zoo/engine/` directory for the engine and propeller files. Preserve
the JSBSim v1.3.3 source paths and licensing in the asset records.

The task selects the aircraft in jsblab and passes the XML entry point and
asset root to the `jsbsim_torch.models` import interface.
`jsbsim_torch` owns parsing, physical validation, model assembly, and
batched execution. Standalone backend users can supply their own asset
roots. Backend assets are for generic examples and reference fixtures.

This follows the local mjlab checkout at
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Its
`src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py` resolves
`xmls/g1.xml` and defines the robot configuration that
`src/mjlab/tasks/velocity/config/g1/env_cfgs.py` selects. The generic
importer in jsbsim_torch performs the corresponding model construction.
TST-230 reviews the asset boundary. TST-112 covers the real C172P files and
their baseline dependencies.

## Generic action and reset interfaces

CHG-041 copied the following files from `thirdparty/mjlab` at commit
`447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Each copy was compared with the
original before applying the adaptations. The Apache license and source notices
follow [the initial port](22-jsblab-environment.md#port-source).

| Path under `src/mjlab/` | Source Git blob | Reused structure |
| --- | --- | --- |
| `managers/action_manager.py` | `ab275d364b31dc0cf77574f46d9b98dc0d945ad3` | Named action terms, flat policy slices, and row-local history reset. Route commands directly to the backend layout. |
| `managers/event_manager.py` | `726396fc5ddbea2d9bc584c1a75fcbc7994bf6ff` | Ordered dispatch at reset with concrete environment indices. Prepare an owned backend state candidate with the backend random stream. |

`ManagerBasedRlEnvCfg.actions` maps backend control names to `ActionTermCfg`.
The mapping's insertion order determines policy columns. The backend layout
determines simulation columns and configured physical units. Every nonempty
control appears exactly once in `actions` or `fixed_controls`. Each action
term can apply scalar or per-column scale and offset with optional
post-transform bounds. `clip_actions` applies to the policy input before
those transformations. With `actions=None`, the policy directly uses the
backend order, as in the initial environment. `action_manager.action` and
`prev_action` record raw policy inputs. `last_action` and the transition's
`processed_actions` carry the held backend command. A reset clears selected
action history rows. Nonfinite inputs retain the backend's row-level fault
semantics.

`ManagerBasedRlEnvCfg.reset_events` composes optional `EventTermCfg` reset
hooks. Each callback receives a `ResetContext` containing the selected row
IDs and a candidate `FlightState`, copied from the simulator's constructor
state by `Simulation.read_initial_state`. Callbacks run in declared order and
may mutate only the candidate. `uniform()` keys draws by the runtime seed,
environment identity, the episode being entered, the term's stream ID, and an
explicit counter. Assign an unused uint32 stream ID to each term and distinct
counters to distinct draws within that term. Resetting subsets in different
orders preserves each environment's samples.

Construction uses the current episode key. Later manual and automatic resets
use the next episode key. An explicit `reset(state=...)` supplies the exact
candidate and bypasses events. The runtime validates and commits the candidate
before advancing its episode keys. These hooks cover initial-state
randomization. Model-parameter updates, commands, curricula, and
time-triggered events retain their own lifecycle requirements.

## Observation history, delay, and noise

CHG-042 copied and compared the following modules from the same local mjlab
snapshot before applying the adaptations. The [initial port](22-jsblab-environment.md#port-source)
records the upstream license.

| Path under `src/mjlab/` | Source Git blob | Reused structure |
| --- | --- | --- |
| `utils/buffers/circular_buffer.py` | `06cc771101d2743ee31074d66346f0334e53bff9` | Time-first circular storage, chronological reads, and row-local backfill. The initial frame fills every slot, so subsequent appends write one slot. |
| `utils/noise/noise_cfg.py` | `7abd30e822fd4a2c5c7d3661c6a68116bd80da80` | Additive uniform and Gaussian transforms with scalar or feature-wise parameters. Draws use the backend's existing `CounterRandom`. |

`ObservationTermCfg.history_length` holds up to that many control frames.
The default of zero exposes one frame. `delay_steps` fixes the lag in control
steps. Each term returns its selected frames oldest first, with features in
their existing order within each frame. The group concatenates these flattened
term histories in declaration order. The first frame fills the window, so
all history features are defined from reset onward.

The environment appends a frame after advancing physics and before auto-reset.
The completed row's final observation preserves its pre-reset history. Manual
and automatic resets backfill the selected rows with their new initial frame
without advancing continuing rows. `get_observations()` reads the cached
snapshot without updating the buffer or sampling noise.

Set `enable_corruption=True` on an observation group to apply its terms'
`UniformNoiseCfg` or `GaussianNoiseCfg` from `jsblab.utils.noise`. The
processing order is raw value, additive noise, clipping, scaling, then delay
and history. Noise parameters use the raw term's units. A uniform range with
equal endpoints or a Gaussian with zero deviation adds a fixed bias.
Nonfinite current measurements mark the row as faulted even when the configured
delay still displays a previous finite sample.

Noise draws use the runtime seed, environment identity, physics tick, episode,
and term stream. Choose distinct stream IDs for independent measurements and
other random processes. Reusing a stream intentionally shares draws between
matching terms. Observation groups default to clean inputs for evaluation.
Multirate sensing, stochastic delay, and dropout retain separate requirements.

## PPO timeout value target

Select `jsblab.rl:FinalObservationPPO` as `algorithm.class_name` in the
rsl-rl runner configuration. On truncated episode ends, it adds
`gamma * V(final_obs)` to the reward stored for PPO. The done mask still
ends the trajectory and prevents the next episode's observations from
entering that value target. True terminations keep their unbootstrapped
environment reward. Continuing rows use rsl-rl's regular advantage
recursion. Logged environment rewards retain their original values. The
critic's recurrent state is restored after the additional value evaluation,
then reset for completed rows by the parent rollout hook.

CHG-043 inspected `thirdparty/mjlab/src/mjlab/rl/runner.py` at the recorded
mjlab snapshot. That class adds save/export behavior. The Milestone 1 proof
uses rsl-rl's public `OnPolicyRunner` and extends only its PPO step hook.
The verified interface target is the workspace's rsl-rl 6.1.0 contract.
[VecEnv contract](https://github.com/leggedrobotics/rsl_rl/blob/v6.1.0/rsl_rl/env/vec_env.py)
and [PPO rollout behavior](https://github.com/leggedrobotics/rsl_rl/blob/v6.1.0/rsl_rl/algorithms/ppo.py).

## User-run verification

TST-341 checks ordered affine mapping and bounds, held controls, fixed channels,
managed history, and rejection of invalid layouts or nonfinite policy rows.
TST-342 checks randomized reset order, explicit-state precedence, and invalid
candidates. TST-343 checks history ordering, lag, reset backfill, and final
snapshots. TST-344 checks additive noise, replay, and configuration validation.
TST-345 checks hand-calculated targets for terminal, timeout, and continuing
rows in the same batch, missing final observations, and GRU critic state
isolation. TST-346 runs one synthetic PPO update through `OnPolicyRunner` and
checks that finite policy parameters change.

Run the three groups from the checkout root. The CPU and CUDA modes use the
installed locked workspace. CUDA mode defaults to `cuda:0` and supports
`JSBLAB_ACCEPTANCE_CUDA_DEVICE` for choosing another CUDA device.

```sh
bash tests/integration/verify_milestone1.sh cpu
bash tests/integration/verify_milestone1.sh isolated
bash tests/integration/verify_milestone1.sh cuda
```

| Mode | Evidence and acceptance | Estimated resources |
| --- | --- | --- |
| `cpu` | 23 environment/PPO tests and 245 backend methods with no failures, errors, skips, or expected failures. Both native precision reports pass all 12 metrics. The zero-wrench throughput report records positive throughput and zero faulted rows. | 1–3 minutes, about 1–3 GiB host RAM, CPU only. |
| `isolated` | uv installs the backend independently. TST-109 matches the import to the installed wheel manifest, checks the absence of jsblab and rsl-rl, and exercises public JSON model load, batched advance, and selective reset. | About 1–3 minutes with cached dependencies. A cold install may download and cache several GiB of Torch and compatible dependencies. CPU only. |
| `cuda` | 245 backend methods on the selected CUDA device with strict device reporting. Both native precision reports pass all 12 metrics. Record the same zero-wrench throughput workload on CUDA. | About 1–5 minutes, 1–3 GiB host RAM and roughly 1–3 GiB device memory for the CUDA runtime plus test allocations. |

Each group produces a fresh `outputs/milestone1/<mode>.*` directory with
`status.tsv`, per-check logs, and source manifests. Backend regression,
native comparison, and throughput also write structured JSON reports.
CPU and CUDA native comparisons reuse the archived v1.3.3 dataset with SHA-256
`096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d`
and the existing metric tolerances. A native rebuild is only needed to
regenerate the archived baseline. [Native baseline provenance](test-results/2026-12-12-native-comparison-matrix.md).

For TST-228/229 manual review, check the module and license sources, dependency
direction, documented backend support, and separation of the synthetic checks
from the C172P demonstration. Record the review and the three run directories
in the [implementation ledger](implementation-status.md) to close Milestone 1.
