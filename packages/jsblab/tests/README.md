# Flight environment and copied framework checks

CHG-082 moves flight task terms to `jsblab.tasks.basic_control.mdp` and keeps
the two registered task IDs. ENV-015–017, TST-393/394 cover the per-aircraft
layout and preserved numerical contracts. Existing tests use the new imports;
post-relocation acceptance is Pending user execution. For focused CLI/task
commands without PPO and their resources, see
[the task organization contract](../../../requirements/28-task-organization.md#user-run-verification).

Run tests yourself from the repository root after `uv sync --locked --all-packages`.

```sh
bash tests/integration/verify_mjlab_port.sh core
bash tests/integration/verify_mjlab_port.sh smoke
```

Core runs 25 methods: 18 native environment/observation/VecEnv/PPO checks,
three typed CLI and checkpoint resolver checks, and four XML/task checks.
It includes one tiny synthetic PPO update on CPU. Smoke adds one real flight
training/export/resume method. See the [integration guide](../../../tests/integration/README.md)
for resources and evidence paths. All changed-source acceptance is Pending
user execution; the assistant has not executed these checks.

The direct environment entry is:

```sh
uv run --locked --package jsblab packages/jsblab/tests/test_env.py -v
```

Purpose: analytic constant-force trajectories, exact control clocks,
pre-reset snapshots, partial/manual reset, backend fault quarantine, explicit
reset candidates, copied reward scaling/logging, copied history/delay, keyed
noise and scheduler randomness, VecEnv mapping, PPO timeout values and GRU
state, plus one synthetic PPO update. Allow 10–60 seconds, up to 2 GiB RAM,
no GPU. This direct command prints to the terminal; the shell runner saves logs.

Traceability: SCP-008/013/014/023, ENV-001–008/010/011/013/014,
RL-001–009, SIM-004–006/011, TST-233/339–346/359–363, CHG-060.
