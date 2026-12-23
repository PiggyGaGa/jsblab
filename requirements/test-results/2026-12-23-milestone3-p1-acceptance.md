# Milestone 3 P0 and P1 acceptance — 2026-12-23

CTL-001–003 · TST-450/454–456 · CHG-116

## Source and evidence

The user ran the CPU, CUDA, `p1-control` and `p1-cruise` modes of
`tests/integration/verify_milestone3.sh` on the CHG-115 working tree.
All four evidence directories record Git HEAD
`0e8f726c6757cef57aeff6dce2a45368aa4680f3` and matching Git status files.
The implementation was uncommitted. The status files identify changed and
untracked files; they do not establish an immutable source hash.

| Execution | Evidence directory | Result |
| --- | --- | --- |
| CPU regression and short PPO runs | `outputs/milestone3/cpu.TWPptc/` | Passed, 25 methods across six suites |
| CUDA two-update smoke runs | `outputs/milestone3/cuda.t1JsH6/` | Passed, two matched no-fault comparisons |
| Full Control training and evaluation | `outputs/milestone3/p1-control.j9MlaM/` | Passed, all three quality comparisons |
| Full Cruise-Joint training and evaluation | `outputs/milestone3/p1-cruise.O0UOvR/` | Passed, all three quality comparisons |

CPU suite counts: `test_flight_control` 6, `test_cruise` 6,
`test_flight_reset` 5, `test_track_task` 4, `test_cruise_training` 3,
`test_ported_training` 1. All logs end with `OK`. Both CUDA smoke evaluations
have zero physics and observation faults. Their envelope violations (12 for
Control, 235 for Cruise-Joint) are short-training results. The smoke gate
only requires functioning training/export/evaluation and no simulation or
observation faults.

## Full training completion

Both runs used CUDA device 0, auto-selected CUDA Graph physics, seed 42,
2,048 environments, 24 steps per rollout and the configured observation
normalization priors, action clipping and exploration parameters. Torch
2.14.1, jsbsim-torch 1.3.3, rsl-rl-lib 6.1.0 and tyro 1.0.17 were recorded.
Both logs contain all 300 learning iterations and 14,745,600 environment
transitions. The final model and exported policy exist in each run directory.

| Metric | Control | Cruise-Joint |
| --- | ---: | ---: |
| First / final mean episode reward | 7.54 / 226.85 | 9.34 / 811.18 |
| First / final mean episode length (steps) | 16.83 / 300 | 23.43 / 900 |
| Recorded learning time | 7 min 31 s | 7 min 16 s |
| Last 50 logged envelope termination values | All zero | All zero |

The two-update Control startup action-rate reward log entries changed from
-10.9786 and -19.0625 in CHG-114 to -0.0002 and -0.0006 in CHG-115.
Initial reward became positive. This supports the benefit of the revised
startup configuration. Concurrent changes to normalization, exploration,
clipping and termination reward prevent isolation of individual effects.

## Policy-quality gates

Each full-run evaluation used 16 rows and 0.2 s control steps, seed 100,
101 or 102, with a matched classical feedback rollout. Control ran for 300
steps (60 s) and Cruise-Joint for 1,500 steps (300 s). All six learned
policy reports and six classical reports have zero physics/observation faults,
zero task terminations and 16 uninterrupted segments per seed.

| Task | Seed | PPO joint in band | PPO sustained rows | Longest PPO joint hold (s) | Classical joint in band | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Control | 100 | 92.50% | 15/16 | 60 | 94.29% | Passed |
| Control | 101 | 92.58% | 15/16 | 60 | 92.48% | Passed |
| Control | 102 | 94.17% | 16/16 | 60 | 91.19% | Passed |
| Cruise-Joint | 100 | 98.66% | 16/16 | 300 | 99.16% | Passed |
| Cruise-Joint | 101 | 99.08% | 16/16 | 300 | 99.35% | Passed |
| Cruise-Joint | 102 | 98.88% | 16/16 | 300 | 99.22% | Passed |

The gates require at least 80% joint in-band coverage and at least 80% of
rows sustaining the joint tolerance for 20 s (Control) or 120 s (Cruise-Joint),
with zero faults and task terminations. Every seed passes every check.
Control covers 14,400 samples with 93.08% joint coverage and 46/48 sustained
rows. Cruise-Joint covers 72,000 samples with 98.87% joint coverage and 48/48
sustained rows. All classical rows meet the sustained-hold thresholds.

### Matched classical comparison

Mean of three equal-length seed evaluations:

| Task / channel | PPO MAE | Classical MAE |
| --- | ---: | ---: |
| Control pitch (deg) | 0.260 | 0.677 |
| Control nose heading (deg) | 3.636 | 2.069 |
| Control TAS (m/s) | 1.213 | 0.699 |
| Cruise-Joint height (ft) | 13.712 | 1.273 |
| Cruise-Joint ground track (deg) | 0.419 | 0.248 |
| Cruise-Joint TAS (m/s) | 0.253 | 0.026 |

Control PPO has a 0.43 percentage-point joint coverage advantage on average,
with lower pitch MAE. Classical feedback has lower heading and speed MAE
and all 48 rows sustain the joint target. Cruise-Joint PPO trails classical
joint coverage by 0.37 percentage points and has higher channel MAE. The
learned Cruise-Joint altitude tail bias magnitude is approximately 12.72 ft
and its TAS tail bias magnitude is approximately 0.251 m/s; drift magnitudes
near the end are small. The historical Cruise seed-100 result in contract 30
achieved 4.57% joint coverage and 89.856° ground-track MAE. Cruise-Joint
achieves 98.66% and 0.468° on seed 100 under its revised training and envelope
contract. The original Cruise task retains its historical result.

Raw action-delta RMS is larger for the learned policies, especially Control
elevator/rudder and Cruise-Joint throttle. Across seeds, Control rudder RMS
is 0.01971 versus 0.000455; Cruise-Joint throttle is 0.01570 versus 0.000588.
These metrics quantify variation in raw clipped commands before physical
actuator response.

## Policy artifacts for P2

- Control: `outputs/milestone3/p1-control.j9MlaM/rsl_rl/c172p_control/2026-12-23_21-19-16_quality/exported/policy.pt`
- Cruise-Joint: `outputs/milestone3/p1-cruise.O0UOvR/rsl_rl/c172p_cruise_joint/2026-12-23_21-20-12_quality/exported/policy.pt`

The P1 acceptance criteria are Passed. Control supplies the pitch/heading/TAS
policy for the next hierarchical-control work. The baseline and learned
policy comparisons support reuse under the declared C172P still-air command
and reset ranges. The evidence uses one training seed per task and three
evaluation seeds, fixed commands within an episode, and one aircraft model.
Independent command transitions, other aircraft, wind disturbances and
multi-agent scenarios remain requirements of subsequent stages. Claims of
general learned-controller superiority require additional evidence.

Comparison JSON SHA-256 values:

| Task / seed | SHA-256 |
| --- | --- |
| Control 100 | `522628049457d414c5c0320191c540ae0850ea1e797d029e6b0b00a5981c251b` |
| Control 101 | `c4c94a163341188a4dfdc5d4ebd39e59706dea4a1faf42f7729d05fc7ca92c08` |
| Control 102 | `a84e7bd22a9b14a0849f1d88df0cff9342b91e55635792b29a0a55808925e91b` |
| Cruise-Joint 100 | `baee05376960fab4416c8fe44a1d350c3300137aa59c2722c229d351f3e9fac6` |
| Cruise-Joint 101 | `a224ebd6bb9c9810d41fc8438cbab1344f5d31fbd511b70deca39e38a1b8cce7` |
| Cruise-Joint 102 | `eaa41ddcc3c103d3bfa103723026e6cc4eb90f4fa382dfdf044061ad3b6fb0f8` |

The assistant inspected and summarized existing user-generated results only.
No training, inference, simulation or executable acceptance checks were run
by the assistant.
