# Flight viewer static preparation

Date: 2026-12-13. CHG-072, VIS-001–004, SCP-023, TST-372–375.

The assistant performed static preparation only. No project module was
imported, policy/checkpoint loaded, server/browser opened, test executed,
simulation advanced, training started or benchmark run.

| Operation | Scope | Recorded outcome |
| --- | --- | --- |
| uv lock metadata resolution | Optional jsblab viewer extra | Resolved 117 packages; Viser 1.1.1 is recorded in uv.lock. The initial offline attempt Failed due to incomplete cached metadata; the online update succeeded without project installation. This is not runtime compatibility evidence. |
| Ruff 0.16.1 formatting | Eleven changed/new Python files listed below | Passed. Formatting applied; import ordering fixes applied. |
| Ruff static checks | Same eleven files, `--isolated --select E4,E7,E9,F,I` | Passed after fixes. This is a scoped check, not a full repository lint/type-check pass. |
| Python 3.10 AST parsing | Same eleven files, `ast.parse(..., feature_version=(3, 10))` under `uv run --locked --no-sync` | Passed. Source text only; no project imports or test discovery. |
| Shell syntax | verify_flight_viewer.sh, verify_milestone1.sh, verify_piston_aircraft.sh | Passed with `bash -n`; scripts not executed. |
| Whitespace | Current tracked diff | Passed with `git diff --check`. |

Python scope:

- `packages/jsblab/src/jsblab/viewer/flight.py`
- `packages/jsblab/src/jsblab/viewer/flight_scene.py`
- `packages/jsblab/src/jsblab/viewer/viser_controls.py`
- `packages/jsblab/src/jsblab/viewer/viser/viewer.py`
- `packages/jsblab/src/jsblab/viewer/__init__.py`
- `packages/jsblab/src/jsblab/viewer/viewer_config.py`
- `packages/jsblab/src/jsblab/scripts/play.py`
- `packages/jsblab/src/jsblab/envs/manager_based_rl_env.py`
- `packages/jsbsim_torch/src/jsbsim_torch/sim/simulation.py`
- `packages/jsbsim_torch/tests/test_simulation.py`
- `tests/integration/test_flight_viewer.py`

All TST-372–375 runtime/manual acceptance remains **Pending user execution**.
Run instructions, estimates and evidence locations are in
[contract 27](../27-flight-viewer.md) and the [viewer guide](../../docs/flight-viewer.md).
The real service test is optional when Viser is absent in a generic test
environment; the dedicated verification script installs the extra and exercises
the service. Existing source-version and historical failed-guard records are
not reclassified by these static checks.
