# Flight task guides

Each registered task has one guide named after its exact task ID.

| Task | Goal | Experiment |
| --- | --- | --- |
| [Jsblab-Heading-C172P](Jsblab-Heading-C172P.md) | Fixed-start ground track hold | `c172p_track` |
| [Jsblab-Turn-C172P](Jsblab-Turn-C172P.md) | Random ground track acquisition | `c172p_turn` |
| [Jsblab-Heading-Trim-C172P](Jsblab-Heading-Trim-C172P.md) | Trimmed ground track hold | `c172p_track_trim` |
| [Jsblab-Heading-Random-C172P](Jsblab-Heading-Random-C172P.md) | Recovery from disturbed trim | `c172p_track_random` |
| [Jsblab-Cruise-C172P](Jsblab-Cruise-C172P.md) | Trimmed recovery with altitude, ground track and airspeed feedback | `c172p_cruise` |

Use the [task template](TEMPLATE.md) when registering a new task. Keep the
guide, registration, environment, algorithm configuration and this index
in sync. Each guide compares the task's train and play conditions side by
side and separates the training budget from the play session limit.
For live diagnostics, see
the [viewer guide](../flight-viewer.md).

See [tracking metrics](../tracking-metrics.md) for headless and Viser reports.

SCP-024 · ENV-020–023 · TST-422–427 · CHG-105–107
