# Flight task guides

Each registered task has one guide named after its exact task ID.

| Task | Goal | Experiment |
| --- | --- | --- |
| [Jsblab-Heading-C172P](Jsblab-Heading-C172P.md) | Fixed-start ground track hold | `c172p_track` |
| [Jsblab-Turn-C172P](Jsblab-Turn-C172P.md) | Random ground track acquisition | `c172p_turn` |
| [Jsblab-Heading-Trim-C172P](Jsblab-Heading-Trim-C172P.md) | Trimmed ground track hold | `c172p_track_trim` |
| [Jsblab-Heading-Random-C172P](Jsblab-Heading-Random-C172P.md) | Recovery from disturbed trim | `c172p_track_random` |
| [Jsblab-Cruise-C172P](Jsblab-Cruise-C172P.md) | Trimmed recovery with altitude, ground track and airspeed feedback | `c172p_cruise` |
| [Jsblab-Control-C172P](Jsblab-Control-C172P.md) | Sampled pitch, nose heading and true airspeed tracking | `c172p_control` |
| [Jsblab-Cruise-Joint-C172P](Jsblab-Cruise-Joint-C172P.md) | Joint altitude, ground track and true airspeed control with envelope limits | `c172p_cruise_joint` |

Use the [task template](TEMPLATE.md) when registering a new task. Keep the
guide, registration, environment, algorithm configuration and this index
in sync. Each guide compares the task's train and play conditions side by
side and separates the training budget from the play session limit.
For live diagnostics, see
the [viewer guide](../flight-viewer.md).

See [tracking metrics](../tracking-metrics.md) for headless and Viser reports.

Select the registered classical controller with `play <task-id> --agent baseline`
using the same options as a trained policy. See the [Control guide](Jsblab-Control-C172P.md)
for a matched comparison covering arbitrary tracking channels.

SCP-024 · ENV-020–023 · TST-422–427 · CHG-105–107
