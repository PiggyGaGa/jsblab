# User-run CPU flight port smoke evidence

Traceability: SCP-006/010/011/013/014/023, ENV-001–008/010/011/013/014,
RL-001–009, SIM-004–006/011, VAL-003/005/006/009,
TST-233/345/346/355/356/358–363, CHG-061.

The user reported successful tests on 2026-12-13. Existing local artifacts
identify run `outputs/mjlab-port/smoke.ryBGSH/`, produced by
`bash tests/integration/verify_mjlab_port.sh smoke`.
The assistant read and archived evidence only; no project logic was rerun.

Functional result: **26/26 test methods Passed on CPU**. Overall shell run:
**Failed at the source-consistency guard**, after all functional/count checks
passed. These two results are recorded separately.

## Executed checks

| Group | Result | unittest time | Evidence |
| --- | --- | --- | --- |
| Environment, observation, VecEnv and PPO | Passed, 18/18 | 0.977 s | [environment.log](mjlab-port-smoke-ryBGSH/environment.log) |
| Typed CLI, registry and checkpoint resolver | Passed, 3/3 | 0.176 s | [cli-registry.log](mjlab-port-smoke-ryBGSH/cli-registry.log) |
| XML controls and registered flight tasks | Passed, 4/4 | 0.548 s | [flight-task.log](mjlab-port-smoke-ryBGSH/flight-task.log) |
| Real PPO, save/export/play and continuation | Passed, 1/1 | 11.134 s | [training.log](mjlab-port-smoke-ryBGSH/training.log) |
| Method-count guards | Passed, all four groups | Not separately timed | [Original status.tsv](mjlab-port-smoke-ryBGSH/status.tsv) |
| Source-consistency guard | Failed | Not separately timed | [sources-unchanged.log](mjlab-port-smoke-ryBGSH/sources-unchanged.log) |

The recorded Git HEAD is `1411ce0c1a096faef9de27c6d12785ee4a1c4b70`.
Source manifests identify the tested working tree, including uncommitted files.
The run metadata records CPU, seed 42, Torch 2.14.1, jsbsim-torch 1.3.3,
jsblab 0.0.0, rsl-rl-lib 6.1.0 and tyro 1.0.17.
[Run metadata](mjlab-port-smoke-ryBGSH/run.json),
[dependency tree](mjlab-port-smoke-ryBGSH/dependencies.txt).
The fixed `2030-...` training-directory names belong to the test fixture;
they are not the execution date.

## Training and export evidence

The real workflow used four environments, four steps per PPO rollout, two
initial updates and one resumed update. Its checks confirmed normal event
logs, periodic model files, configuration records, checkpoint identity checks,
export equality, checkpoint/export rollouts and common-counter continuation.
The [JSON summary](mjlab-port-smoke-ryBGSH/training-verification.json) records:

- Maximum actor parameter change: `0.0012832283973693848`.
- Maximum actor/TorchScript export error: `0.0`.
- Initial checkpoint iteration `1`; resumed iteration `2`.
- Both policy paths: four environments, eight steps, held-out seed `100`.
- Both policy paths: mean reward `0.8712380453944206`, zero simulation faults,
  zero observation faults and zero altitude-limit terminations.
- Both policy paths: mean altitude error `11.62640380859375 ft`, mean absolute
  track error `2.2682151794433594 deg`, tolerance fraction `1.0`.

The short rollout checks pipeline agreement; it does not establish long-horizon
tracking improvement, convergence or general aircraft compatibility.

## Source-consistency failure

The original before/after manifests differ only by removal of nine Python
files below `packages/jsblab/src/jsblab/asset_zoo/robots/`:

- `__init__.py`.
- `i2rt_yam/__init__.py`, `i2rt_yam/yam_constants.py`.
- `sharpa_wave/__init__.py`, `sharpa_wave/sharpa_constants.py`.
- `unitree_g1/__init__.py`, `unitree_g1/g1_constants.py`.
- `unitree_go1/__init__.py`, `unitree_go1/go1_constants.py`.

No retained Python file changed between the two manifests. A static hash
comparison also confirmed that the current files match the recorded after
manifest. These robot files are outside the configured flight import path.
Nevertheless the guard monitors the complete selected source tree, so its
failure is genuine and the original Failed status is preserved.
[Before manifest](mjlab-port-smoke-ryBGSH/sources.sha256),
[after manifest](mjlab-port-smoke-ryBGSH/sources-after.sha256).
No manifest, output status or test criterion was rewritten to make the run pass.

For a clean overall smoke record, keep source files unchanged while the user
runs `bash tests/integration/verify_mjlab_port.sh smoke` again. The existing
command/resources/output locations remain in the integration guide. This
rerun is Pending user execution; it has not been performed by the assistant.

TST-233 manual source-reuse review remains Planned. CUDA, full native
comparison, the long-horizon policy/zero baseline gate, multi-GPU, ONNX and
performance checks have no new execution evidence from this run.
