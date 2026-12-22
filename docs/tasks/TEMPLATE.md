# <registered task ID>

Task family, aircraft and experiment directory.

## Objective and start

State the flight phase, goal, references, command source, coordinate system,
units, trim assumptions and success criteria.

## Inputs and outputs

List the ordered actor and critic observations, shapes, units, normalization,
noise and delays. Specify action order, units, bounds, scaling, commanded
actuators, held controls and control and physics rates.

## Domain randomization

List active variations with units, ranges, distributions, correlations,
sampling schedule, seed and configuration path. Separate configurable but
disabled variables from features that require new implementation. Explain
how to repeat a run and select held-out conditions.

## Reward and algorithm loss

Give each reward and penalty, sign, weight, saturation, time scaling and
terminal contribution. Describe the optimization losses, coefficients and
tradeoffs. Identify important unpenalized behavior.

## Train and play termination conditions

Link the task registration and its factories. Compare the actual
`env_cfg` and `play_env_cfg` settings side by side. Document any terms
added, changed or removed in play, including overrides and fault handling.

| Condition | Train | Play |
| --- | --- | --- |
| Episode limit | Duration, control steps and override | Default to no timeout. Explain any explicit limit. |
| Task terms | One row for each configured condition | Threshold or disabled |
| Simulator and observation faults | Behavior per environment | Behavior per environment and viewer |
| Reset | Restored state and resampling | Restored state and resampling |

### Training horizon and stopping criteria

List every episode termination or truncation reason, including success,
failure, time limits and simulator or observation faults. Give the exact
comparisons, units, boundary behavior, timing, bootstrap treatment and
configuration keys. Identify which criteria only affect reward. Describe
the post-reset state and which variables are resampled.

Document the training run's stopping criteria separately. Include the
default update budget, steps per update, early stopping rules if any and
the command-line overrides.

## Play and evaluation

Describe play overrides, episode and session limits, reset triggers,
fault behavior, metrics, thresholds and limitations.

## Train

Provide a complete repository-root command with the registered task ID,
device, batch size, rollout length, update budget, seed and output directory.

## Play

Provide runnable baseline and trained commands. Explain checkpoint or policy
selection, compatibility, browser controls, stopping conditions and where to
find output. Include a repeatable headless comparison where supported.

## Sources

Link registration, task configuration, MDP terms and algorithm definitions.
Record the requirement, check and change IDs for this guide.

Template contract · SCP-024 · ENV-020 · TST-422/423 · CHG-105/106
