# Cross-package acceptance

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

Milestone 2 smoke runs the 27-method aircraft suite and 245-method CPU backend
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
