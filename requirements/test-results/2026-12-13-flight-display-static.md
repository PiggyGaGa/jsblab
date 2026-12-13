# Separate flight display static preparation

CHG-076; VIS-008–010, SCP-008/023, TST-381–384. Date: 2026-12-13.

The assistant did not import project modules or execute tests, a viewer/service,
browser, policy rollout, simulation or training. Runtime/manual acceptance is
**Pending user execution**. Earlier failed execution records are unchanged.

| Static operation | Recorded outcome |
| --- | --- |
| Source/API inspection | Adjacent mjlab plotter/overlay/viewer/config sources and installed Viser public GUI methods were read. Installed package metadata reports Viser 1.1.1. No package was installed and no lock/dependency edit is required for this extension. |
| Ruff formatting | Passed for the thirteen Python files below. |
| Scoped Ruff checks | `--isolated --select E4,E7,E9,F,I` Passed for those files; no full-repository lint/type-check pass is claimed. |
| Python 3.10 syntax | `ast.parse(..., feature_version=(3, 10))` under `uv run --locked --no-sync` parsed all thirteen files; no project import or test discovery. Passed. |
| Shell syntax | `bash -n tests/integration/verify_flight_viewer.sh` Passed; script not executed. |
| Whitespace | `git diff --check` Passed for the tracked diff. |

Python scope: `viewer/flight.py`, `flight_panel.py`, `flight_scene.py`,
`flight_widgets.py`, `flight_telemetry.py`, `viewer_config.py`,
`viewer/viser/term_plotter.py`, `entity/entity.py`, `entity/piston.py` and
`envs/mdp/flight_actions.py` under `packages/jsblab/src/jsblab`, plus
`tests/integration/test_flight_display.py`, `test_flight_viewer.py` and
`test_flight_panel.py`.

The API review uses public Viser creation/placement/value/visibility/removal
operations. An unexported root-level progress-bar class name is not assumed;
the service test checks the public returned handle's actual value instead.
The new widget module composes existing components, and the copied mjlab
plotter retains its lifecycle with a public initial-selection extension.

Source checkout/file hashes: `requirements/references/flight-display-mjlab-source-2026-12-13.*`.
User command: `bash tests/integration/verify_flight_viewer.sh`, approximately
1–5 minutes after downloads, CPU/up to 4 GiB RAM, evidence under
`outputs/flight-viewer/cpu.<suffix>/`. Manual long-flight/panel/camera checks
are separate. See [the contract](../27-flight-viewer.md) and
[the viewer guide](../../docs/flight-viewer.md).
