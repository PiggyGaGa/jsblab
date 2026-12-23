# Flight task families

Each registered ID has a [task guide](../../../../../docs/tasks/README.md).
Add the guide and index entry with the registration using the
[template](../../../../../docs/tasks/TEMPLATE.md) (SCP-024, TST-422).

Register separate `env_cfg` and `play_env_cfg` instances for each task,
using the same factory with `play=True` for playback. Give each mode a
fresh termination dictionary. The default play horizon is `None`. Compare
both configurations in the guide (ENV-020, TST-423). See the
[basic-control registrations](basic_control/config/c172p/__init__.py).

Classify tasks by their objective, using the copied mjlab registry and importer.
Aircraft-specific registration lives in `config/<aircraft>/__init__.py`; common
environment configuration and task terms remain independent of the aircraft.
Traceability: ENV-015–017, SCP-022/023, TST-393/394, CHG-082.

| Directory | Objective | Contents |
| --- | --- | --- |
| `basic_control/` | Body-rate, attitude and basic flight-state commands such as altitude, airspeed and heading/ground track. | C172P heading, turn, trim, recovery, cruise and pitch/heading/airspeed control. |
| `tracking/` | Follow a given position, geometric path or time-referenced trajectory. | Scaffold only; no registered tasks. |
| `takeoff_landing/` | Control takeoff, approach, flare and landing phases. | Scaffold only; no registered tasks. |
| `navigation/` | Choose destinations/routes or actions for search and obstacle-aware navigation. | Scaffold only; no registered tasks. |
| `multi_agent/` | Coordinate or compete with interacting aircraft. | Scaffold only; no registered tasks. |

Rate, attitude and flight-state control share the `basic_control` family. Their
command, observation, action, reward and acceptance contracts can still differ;
sharing a directory does not force a universal controller or reward.
`tracking` follows a supplied reference; `navigation` selects where/how to go.
Represent wind, parameter variation and degradation through scenario
configuration over the relevant task. Algorithms do not define task families.

```text
basic_control/
├── __init__.py
├── basic_control_env_cfg.py
├── mdp/
│   ├── __init__.py
│   ├── commands.py
│   ├── attitude_control.py
│   ├── observations.py
│   ├── rewards.py
│   ├── terminations.py
│   ├── events.py
│   └── metrics.py
└── config/
    ├── __init__.py
    └── c172p/
        ├── __init__.py
        ├── env_cfgs.py
        └── rl_cfg.py
```

`Jsblab-Heading-C172P` and `Jsblab-Turn-C172P` retain their IDs, experiment
names, numerical settings and headless report fields. Despite the first ID's
name, its angular objective is ground track, not body yaw; speed is not a policy
target and throttle remains fixed. The former `jsblab.tasks.flight` implementation
has moved; internal imports should use `jsblab.tasks.basic_control`.

`Jsblab-Heading-Trim-C172P` selects a [level trim](../../../../../requirements/29-level-trim.md)
at initialization and records runs under `c172p_track_trim`. The three policy
actions drive the normal surface channels around the solved trim commands.

[Cruise](../../../../../docs/tasks/Jsblab-Cruise-C172P.md) uses
`configure_cruise` on a fresh track configuration. It adds speed control,
trim-relative throttle and rate feedback. Set `post_train_eval_steps` at
registration for an automatic exported-policy evaluation (ENV-021–023).

Use [contract 28](../../../../../requirements/28-task-organization.md) for the
source mapping, user-run regression commands and evidence boundaries. No
future-family scaffold registers a placeholder task.
