# Get started

Run from the repository root. JSBLab uses the copied mjlab configuration,
registry, manager and rsl-rl workflows, with `jsbsim_torch` flight bindings.
Registered aircraft and task configurations supply the example-specific data.
Traceability: SCP-008/013/014/016/022/023, RL-001/006/007/009,
TST-233/359–363, CHG-060.

## Install and select a task

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --locked --all-packages
uv run --locked --package jsblab list-envs
```

The workspace shares one `.venv` and lockfile. See the [registered task
guides](tasks/README.md) for each example and its exact ID. Training and play use the
same task registry, with separate train/play configurations. Change aircraft
parameters in task configuration; the common CLI does not select a hardcoded
C172P model. For dependency operations see [environment conventions](environment.md).

## Train

A small CPU workflow example:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids None --env.scene.num-envs 8 \
  --agent.max-iterations 2 --agent.num-steps-per-env 4 \
  --agent.seed 0 --agent.run-name quickstart
```

This uses mjlab's typed CLI and boolean/collection parsing conventions.
`--gpu-ids None` selects CPU. For one CUDA GPU, use `--gpu-ids '[0]'`.
`train` is the console entry for `-m jsblab.scripts.train`; `play` similarly
maps to `jsblab.scripts.play`.

The small budget demonstrates the pipeline and does not establish convergence.
Allow a few minutes and up to 2 GiB RAM as a planning estimate, excluding
first-time dependency downloads. No GPU is needed for this example.

Training prints the absolute run directory:

```text
<log-root>/<agent.experiment-name>/<YYYY-MM-DD_HH-MM-SS>[_agent.run-name]/
```

Defaults follow mjlab: `--log-root logs/rsl_rl`, 300 iterations, 24 rollout
steps and seed 42. The flight task preset supplies the experiment name
`c172p_track`, 64 environments and a local TensorBoard logger. A run name
is optional. An existing directory is rejected before constructing the
simulation. A same-second collision requires another run name or timestamp.

| Output | Purpose |
| --- | --- |
| `params/env.yaml`, `params/agent.yaml` | Environment and agent configuration snapshots. |
| `model_<iteration>.pt` | Periodic and final runner checkpoints; interval set by `--agent.save-interval`. |
| TensorBoard event files | The runner's normal training and episode metrics. |
| `run.json` | Flight task ID, model fingerprint, actual versions, seed, device and recovery level. |
| `exported/policy.pt` | Deterministic TorchScript policy including observation normalization. |

For a larger GPU run:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.max-iterations 300 --agent.run-name cuda
```

Allow tens of minutes to several hours, up to 4 GiB RAM and roughly 1–3 GiB
VRAM as initial planning estimates. Evaluate the policy against the task's
criteria. Select `Jsblab-Turn-C172P` for random initial headings and targets;
there is no separate `--random-turn` training convention.

The copied multi-GPU launcher uses the optional `distributed` dependency:
`uv sync --locked --package jsblab --extra distributed`. Its acceptance is
separate from the single-device commands here. ONNX export dependencies are
also optional (`--extra export`); TorchScript requires neither extra.

## Play a checkpoint

Replace `<timestamp>` with the timestamp printed by training. Choose an
actual `model_<iteration>.pt` from that directory; the two-iteration example
starts at iteration zero and writes `model_1.pt` as its final checkpoint.

```sh
JSBLAB_RUN_DIR="logs/rsl_rl/c172p_track/<timestamp>_quickstart"
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --checkpoint-file "$JSBLAB_RUN_DIR/model_1.pt" \
  --device cpu --num-envs 4 --steps 8 --seed 100 \
  --output "$JSBLAB_RUN_DIR/evaluation.json"
```

This follows mjlab's task-first play and `--checkpoint-file` convention.
Flight execution is headless by default: `--steps` bounds the rollout and `--output`
writes numerical evidence. Its parent directory must exist. The evaluator
uses play configuration, a held-out default seed of 100, and the same action
processing as training. It checks checkpoint task and backend model identity.
No simulation or RNG snapshot is restored for evaluation.

For optional interactive 3D playback, use `--extra viewer` with uv and
`--viewer viser` with play. See [the browser viewer guide](flight-viewer.md)
for aircraft/trail display, playback controls and user-run verification
(VIS-001–004, TST-372–375, CHG-072).

To run the exported TorchScript policy without constructing a training runner:

```sh
uv run --locked --package jsblab play Jsblab-Heading-C172P \
  --policy-file "$JSBLAB_RUN_DIR/exported/policy.pt" \
  --device cpu --num-envs 4 --steps 8
```

Keep the export under its run directory so `run.json` can check its identity.
The flight-specific `--policy-file` path serves the standalone-export contract.
For a full Heading or Turn training horizon, use `--steps 299 --episode-length-s 59.8`.
For throttle control and a longer horizon see [Cruise](tasks/Jsblab-Cruise-C172P.md).
Play has no timeout by default. See [task guides](tasks/README.md) and
[continuous flight](flight-viewer.md#episode-and-session-limits). Increase evaluation environments
and select CUDA as needed. Use `--agent zero` or `--agent random` for the
copied play workflow's baseline policies. Flight task metrics include altitude
and track errors, tolerance fraction and altitude-limit terminations. Simulation
and observation faults make play fail. Allow a few minutes and up to 2 GiB RAM
for the short CPU example.

## Resume

Resume selection uses mjlab's agent fields and checkpoint resolver:

```sh
uv run --locked --package jsblab train Jsblab-Heading-C172P \
  --gpu-ids None --env.scene.num-envs 8 \
  --agent.resume True --agent.load-run '<timestamp>_quickstart' \
  --agent.load-checkpoint 'model_1.pt' \
  --agent.max-iterations 2 --agent.num-steps-per-env 4 \
  --agent.seed 0 --agent.run-name quickstart_resumed
```

Replace `<timestamp>` above. `load-run` is matched within the selected
log root and experiment group. The existing resolver selects the latest
matching run and checkpoint. `max-iterations` adds training iterations to
the restored progress. Resume restores model, optimizer, normalization,
iteration and the environment common step counter. It starts fresh flight
episodes; exact simulation/RNG continuation is not claimed. Backend model and
task fingerprints must match. Use the same model and agent architecture as
the source run. This two-update continuation creates a new timestamped
`_quickstart_resumed` run with `model_3.pt`. Use an actual saved checkpoint
or a matching expression for other runs. For the larger experiment and
its evaluation and continuation commands, see the [Heading task guide](tasks/Jsblab-Heading-C172P.md#milestone-2-training-single-cuda-gpu).

## Verify and extend

The user runs verification. [Port verification](../tests/integration/README.md)
lists commands, purpose, resources and evidence locations. Workflow examples
alone do not establish task acceptance.

- [Documentation index](README.md).
- [Flight binding and reuse contract](../requirements/25-copied-mjlab-flight-adaptation.md).
- [Architecture and requirements](../requirements/README.md).
- [Milestone acceptance](../requirements/23-generic-milestone.md).
- [Implementation status](../requirements/implementation-status.md) and [test evidence](../requirements/test.md).
