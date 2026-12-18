# Cross-package acceptance

## Editable aircraft assets

CHG-083 removes both project-added JSBSim-SHA256SUMS files and the catalog's
mandatory baseline-byte/dependency-set comparison. TST-395 replaces the two
old rejection expectations with valid XML-edit and aircraft-local reference
loading cases, keeping the same test count. Per-file digests/model identity,
XML validation and existing checkpoint/export model-ID checks remain separate.
TST-396 is manual documentation review; runtime checks are Pending user execution.

```sh
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_aircraft_xml.py' -v
```

Purpose: editable catalog loading, dynamic XML references, existing malformed/
missing/unsupported-source cases and SI/propeller regression. CPU only, no
training; allow 5–30 seconds after setup and up to 2 GiB RAM as planning estimates.
The direct command prints to the terminal. For recorded broader checks use
`bash tests/integration/verify_piston_aircraft.sh`: CPU, roughly 1–5 minutes,
up to 3 GiB RAM, with results under `outputs/piston-aircraft/cpu.<suffix>/`.
Its before/after source guard compares the files present at run start and end;
it does not compare edited assets against a fixed upstream checksum list.
Do not edit inputs during that recorded run. The assistant runs neither command.

## Task-family reorganization

ENV-015–017, TST-393/394, CHG-082 relocate the two C172P tasks into
`basic_control/config/c172p`, split MDP terms and create four unregistered future
families. The existing CLI test now also checks discovered per-aircraft profiles,
train/play command isolation and generic entity binding; environment/task tests
import the new canonical MDP exports. No test counts or runtime expectations are
reduced. All post-relocation checks are **Pending user execution**.

For the focused seven-method CLI/XML/task check without PPO training:

```sh
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_train_cli.py' -v
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_track_task.py' -v
```

Allow 5–30 seconds, CPU, up to 2 GiB RAM after dependency setup; results print
to the terminal. For recorded 25-method regression use
`bash tests/integration/verify_mjlab_port.sh core`: 10–60 seconds, CPU, up to
2 GiB RAM, including a tiny synthetic PPO update, with evidence under
`outputs/mjlab-port/core.<suffix>/`. Optional `smoke` adds a real flight
training/export/continuation workflow: 1–5 minutes, CPU, up to 3 GiB RAM, under
`outputs/mjlab-port/smoke.<suffix>/`. These are planning estimates. See
[contract 28](../../requirements/28-task-organization.md) for exact scope.
The assistant does not execute these checks.

## Native flight Viser viewer

```sh
bash tests/integration/verify_flight_viewer.sh
```

VIS-001–004, TST-372–374: backend simulation/selected-snapshot regression,
coordinate and trajectory checks, reused playback scheduling/widgets,
faults/camera/lifecycle, CLI routing, a real Viser/native two-step service check
and a two-step headless rollout. CPU only, no PPO training or trained-policy
load; allow 1–5 minutes after downloads and up to 4 GiB RAM. The script installs
the optional viewer extra using uv, records source hashes and package versions,
and writes logs/status/report to `outputs/flight-viewer/cpu.<suffix>/`.
The real service test binds an ephemeral loopback port and closes it on exit.
Status: **Pending user execution**. For TST-375's separate browser/checkpoint/
export review and resources, see [the viewer guide](../../docs/flight-viewer.md).

CHG-073 adds the common panel checks (VIS-005–007, TST-376–378) to the same
script: task-independent pure native readback, wind/height/reference semantics,
low-speed/missing signals, aircraft-owned rotor/fuel bindings, action processing,
history lifecycle, escaping and real-service plotter/snapshot integration.
The existing CPU/resource/output allowance applies; no training occurs.
TST-379 browser review and TST-380 package-license/notice review are separate
manual items. All new acceptance remains Pending user execution.

CHG-076 adds `test_flight_display.py` (VIS-008–010, TST-381–383) to this same
script and extends the native service case: fixed-origin attitude under large
displacements, separate camera states, retained world data, real docked panels,
active reused plots, native read-only widgets, command bounds and fuel capacity
bars/N/A. No custom renderer or additional dependency is required. The CPU
1–5 minute/up-to-4-GiB planning allowance and output directory remain the same.
TST-384 is a separate 5–10 minute manual browser review; all new runtime checks
are Pending user execution. Earlier failed results are preserved.

CHG-077 adds Plotly to the optional viewer extra and adds
`test_spatial_trajectory.py` (VIS-011/012, TST-385–387). The real Viser service
case now checks independent 2D/3D add_plotly panels wired to the actual scene
trail. Additional tests cover chronological loops, metric scales/markers,
bounded retention, refresh throttling, reset/clear/row boundaries, per-plot
Fit/navigation and cleanup. Attribute histories remain a separate auxiliary
page. The script exports the existing JSBLAB_VERIFY_DIR convention and writes
synthetic `trajectory-2d.plotly.json` / `trajectory-3d.plotly.json` fixtures into
its evidence directory. Run `uv sync --locked --package jsblab --extra viewer`
before manual play. CPU/resource estimates remain 1–5 minutes after downloads,
up to 4 GiB RAM, no training. TST-388 browser rendering/interaction review is
separate; new runtime acceptance remains Pending user execution.

The user runs all commands below. Current port checks are Pending user
execution (CHG-060). Run from the repository root after:

```sh
uv sync --locked --all-packages
```

## Copied mjlab flight port

```sh
bash tests/integration/verify_mjlab_port.sh core
bash tests/integration/verify_mjlab_port.sh smoke
```

| Mode | Purpose | Planning resources | Output |
| --- | --- | --- | --- |
| `core` | 18 native environment/observation/VecEnv/PPO methods, three typed CLI/registry/checkpoint methods and four XML/task methods. Includes one tiny synthetic PPO update. | CPU, no CUDA or native compiler; about 10–60 seconds and up to 2 GiB RAM, excluding installation. | `outputs/mjlab-port/core.*/` |
| `smoke` | Core plus one real flight workflow method: two PPO updates, periodic saves, actual parameter change, event logs, export equality, checkpoint/export rollout, identity rejection, and one resumed update. | CPU, no CUDA or native compiler; about 1–5 minutes and up to 3 GiB RAM. | `outputs/mjlab-port/smoke.*/`, with `training-*/training-verification.json` and real run directories. |

Each mode records the Git revision, source digests, dependency tree, per-group
logs and `status.tsv`. These are estimates rather than measurements of the
new revision. The assistant has not executed either mode.

Traceability: SCP-008/011/012/013/014/016/022/023, ENV-001–008/010/011/013/014,
RL-001–009, SIM-004–006/011, TST-233/339–346/355/356/359–363.
[Reuse and binding contract](../../requirements/25-copied-mjlab-flight-adaptation.md).

## Training argument and directory checks

For only the three CLI checks:

```sh
uv run --locked --package jsblab -m unittest discover \
  -s tests/integration -p 'test_train_cli.py' -v
```

TST-359/362 check real tyro parsing and registry configuration isolation,
namespace/import independence from MuJoCo/Warp, copied timestamp naming,
checkpoint regex ordering and refusal to overwrite a directory before
constructing an environment. They do not train or step physics. Allow 5–15
seconds and up to 1 GiB RAM for imports; output goes to the terminal.

## Milestone acceptance

```sh
bash tests/integration/verify_milestone1.sh cpu
bash tests/integration/verify_milestone2.sh smoke
bash tests/integration/verify_milestone2.sh full
```

Milestone 1 retains its CPU/CUDA/isolated workflow; its environment count is
now 18 methods and current-source acceptance must be rerun. Historical
23-method evidence is not relabeled. Commands for CUDA/isolated runs and
backend resources remain in the [milestone contract](../../requirements/23-generic-milestone.md#user-run-verification).

Milestone 2 smoke runs the 32-method aircraft suite (including five
[level trim checks](../../requirements/29-level-trim.md)) and 246-method CPU backend
regression, the port core checks, short task-first train/play/export and zero
baseline rollouts, and agent-configured checkpoint continuation. Allow about
1–5 minutes and up to 3 GiB RAM on CPU. Evidence goes under
`outputs/milestone2/smoke.*/`, `outputs/piston-aircraft/cpu.*/` and
`outputs/mjlab-port/core.*/`.

Full mode additionally builds the pinned native C172P exporter, compares its
trace, and enforces improvement over a matched zero-action baseline. It needs
CMake, a C++17 toolchain and the local JSBSim baseline. Default training uses
one CUDA GPU, 256 environments, 300 iterations and 24 rollout steps. Allow
tens of minutes to several hours, up to 4 GiB RAM, roughly 1–3 GiB VRAM and
a few GiB for native build files. Use `JSBLAB_M2_DEVICE`, `JSBLAB_M2_ENVS`
and `JSBLAB_M2_ITERATIONS` to select the device and budget. Output goes under
`outputs/milestone2/full.*/` plus the nested evidence directories.

The report gate compares task/model ID, seed, batch and steps before checking
reward, tolerance fraction and altitude terminations. Both rollouts must have
zero simulation/observation faults. See [Milestone 2 acceptance](../../requirements/23-generic-milestone.md#unified-milestone-2-acceptance)
for physical tolerances. A small workflow pass does not establish convergence,
CUDA correctness, native parity, multi-GPU support or performance acceptance.
