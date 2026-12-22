# Closed-loop tracking metrics

Read `task_metrics.tracking` in headless JSON or `session_metrics.tracking`
in a Viser report written with `--output`. The online plots show the selected
environment. The report covers every simulated row, including hidden ones.
Use matched headless runs for comparisons because manual resets and changes
of selection or playback speed are possible in Viser.

## Evaluate a previously trained Heading policy

From the repository root, set the run directory to an existing training run.
This example keeps the original 11-input, three-output policy and extends
the viewing horizon. It does not retrain or change the policy.

```bash
RUN="logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2"
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --agent trained --checkpoint-file "$RUN/model_299.pt" \
  --device cpu --num-envs 4 --seed 100 --steps 1500 \
  --output "$RUN/continuous-evaluation.json"
```

For Cruise use the [matched baseline and export commands](tasks/Jsblab-Cruise-C172P.md#play-and-evaluation).
Keep the task ID, aircraft, seed, step budget, episode limit, termination
settings and batch size identical within each comparison. A zero-action
Cruise baseline uses trim throttle. Zero action in the original Heading
task uses the original fixed throttle.

## Read the report

Channels are named with their physical units. Height uses ft, ground track
uses deg and airspeed uses m/s. Error is actual minus commanded. A segment
starts after a reset and ends at the next reset or report boundary. A
terminal observation is counted once. Reset states seed the next segment
and do not count as control steps.

| Field | Meaning |
| --- | --- |
| `mae`, `rmse`, `peak_absolute_error` | Absolute mean, root mean square and peak magnitude across all transitions. |
| `fraction_in_band`, `joint_fraction_in_band` | Fraction of samples within an inclusive per-channel tolerance or all tolerances simultaneously. |
| `tail_bias`, `mean_absolute_tail_bias` | Signed mean of segment tail means and mean of their magnitudes. The default tail is the last 10 s of each eligible segment. This estimates steady-state error only if the response has settled. |
| `mean_absolute_drift_per_s` | Mean magnitude of net error change divided by simulated duration, from each reset to segment end. This includes initial recovery. |
| `tail_drift_per_s`, `mean_absolute_tail_drift_per_s` | Signed and absolute mean slopes between the oldest and newest samples of the final window. A positive height slope indicates continued climbing relative to a fixed reference. |
| `settled_fraction`, `mean_settling_time_s` | Fraction of segments ending with at least one full consecutive in-band window, and mean time to final entry among those segments. A segment staying in band from reset has settling time zero. |
| `mean_overshoot`, `overshoot_segments` | For starts outside the tolerance, mean peak excursion beyond the target opposite the initial error and count of eligible segments. Failure to cross gives zero. Check settling separately. |
| `action_delta_rms` | Per-action RMS of successive raw policy output changes in action order. Excludes the first action after each reset. |
| `longest_segment_s`, `longest_joint_hold_s` | Longest continuous flight and longest uninterrupted in-band run observed in any row. |
| `fraction_of_rows_with_sustained_hold` | Fraction of rows that ever achieved the configured hold duration (default 120 s) without a reset or excursion. |

Sample metrics weight every transition equally. Segment metrics weight
each eligible segment equally. `segments` includes active segments with
samples. `tail_segments` counts full windows. Unavailable estimates are
`null`. Drift and overshoot unwrap successive angular changes before
accumulation. The tail bias is mapped back to the principal angle interval.
Use fixed setpoints within each segment. Split segments on reference changes
when adapting the accumulator to tasks with moving commands.

A single aggregate can hide divergence. Check fault counts, altitude
terminations, peak errors, sustained holds, and absolute tail drift together.
Compare the number of segments with the batch size. Repeated short flights
can produce low mean errors without a single long hold.

ENV-022/023 · TST-424–427 · CHG-107
