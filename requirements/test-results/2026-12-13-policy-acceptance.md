# Milestone 2 user-run policy and continuation review

Date: 2026-12-13 (Asia/Shanghai). Traceability: SCP-013/016/021–023,
RL-001/006/007/009, APP-010, VAL-003/005/006/009, ARC-012,
TST-358/363/371, CHG-071.

## Recorded inference and baseline results

The user reports completing the commands. Read-only inspection of the final
reports finds matching task, backend model identity, seed 100, 16 environments
and 299 control steps for all three rollouts. Both comparison reports record
all seven checks true and `passed: true`. The values below also support those
checks against the currently saved baseline (whose modification time is later
than the comparison files). No comparison script was rerun by the assistant.

| Metric | Checkpoint | Exported policy | Zero-action baseline |
| --- | ---: | ---: | ---: |
| Mean reward per transition | 0.5370959711 | 0.5370959711 | 0.3001308021 |
| Mean absolute altitude error, ft | 91.8650 | 91.8650 | 322.5117 |
| Mean absolute ground-track error, deg | 14.6954 | 14.6954 | 80.3024 |
| Fraction within 150 ft and 8 deg | 0.2943143813 | 0.2943143813 | 0.0702341137 |
| Simulation / observation faults | 0 / 0 | 0 / 0 | 0 / 0 |
| Altitude-limit terminations | 0 | 0 | 0 |

Checkpoint and exported-policy report values are identical. This is aggregate
rollout agreement, not a new per-action equality test. The earlier CHG-061
CPU smoke's exact actor/export check remains separate historical evidence.
The seed-100 baseline-improvement gate is **Passed** for both policy forms.
Only 29.43% of samples satisfy both tolerances, so this does not demonstrate
precise tracking across the whole episode or generalization to other seeds,
tasks, aircraft or weather conditions.

## Short continuation

Two user-run continuation directories are present:

- `2026-12-13_21-48-40_milestone2_resume_check`
- `2026-12-13_22-18-19_milestone2_resume_check`

Both agent configurations select the original run's `model_299.pt`,
`resume: true`, one additional update, seed 42 and 24 rollout steps.
Both run records identify CUDA, the same task and backend model. Each has
`model_300.pt` and a new `exported/policy.pt`. Copied TensorBoard data records
one learning update at iteration 300, with finite logged metrics, value loss
90.8901, surrogate loss 0.000456636 and mean policy std 0.0659823. Thus the
user-run load/update/save/export continuation workflow is **Passed** for this
scope. The assistant did not load checkpoints or inspect optimizer tensors;
no exact simulator/RNG restoration or updated-policy quality claim is made.

The short runs' mean completed-episode length 11.45 and return 10.9264 should
not be compared directly with the original final full-horizon training means.
The training entry point starts fresh episodes with randomized initial episode
lengths, and one 24-step rollout only observes an initial partial sample.
There is no recorded altitude-limit termination in these two updates.

## Evidence and remaining boundary

[Archived reports, run/config metadata, scalar summaries and file lists](2026-12-13-policy-acceptance/)
preserve the evidence without copying policy/checkpoint binaries. Event parsing
used TensorBoard's existing reader on temporary copied files; it imported no
project modules and loaded no policy. The assistant ran no tests, rollout,
training, numerical simulation, benchmark or comparison script.

TST-371 packaging/inference retry is **Passed** in the recorded user environment:
the corrected package metadata allowed checkpoint and export inference to
complete. No isolated wheel/sdist packaging test is claimed.

The requested training/checkpoint inference/export inference/matched baseline/
short continuation workflow has now completed. TST-358/363's corresponding
CUDA workflow portions are **Passed**. A fresh whole-suite/source-consistency
guard, current per-action export equality, explicit parameter/counter assertions
and broader policy/native acceptance are not established by these reports.
Earlier Failed source guards and source-version boundaries remain unchanged.
