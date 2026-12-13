# Spatial trajectory implementation and static preparation

Date: 2026-12-14. CHG-077, VIS-011/012, TST-385–388.

The assistant did not import project modules, instantiate Plotly figures,
execute tests, start a service/browser/viewer, run a policy or advance physics.
All new spatial/runtime/manual acceptance remains **Pending user execution**.

| Static operation | Recorded outcome |
| --- | --- |
| Dependency metadata | `uv lock` resolved 120 packages, adding Plotly 7.2.0 and Narwhals 2.30.0/2.31.0 variants. Only the viewer extra changes; no project install/sync or runtime version check was performed. |
| Formatting/scoped Ruff | Passed on seven Python files below, using formatting and `--isolated --select E4,E7,E9,F,I`. This is not a full-repository lint/type-check pass. |
| Python 3.10 syntax | `ast.parse(..., feature_version=(3, 10))` under uv parsed all seven files without project imports. Passed. |
| Shell syntax | `bash -n tests/integration/verify_flight_viewer.sh` Passed; script not executed. |
| Whitespace | `git diff --check` Passed for the tracked diff. |

Python scope: `flight_trajectory.py`, `flight_panel.py`, `flight.py`,
`flight_scene.py` and `viewer_config.py` under
`packages/jsblab/src/jsblab/viewer`, plus
`tests/integration/test_spatial_trajectory.py` and `test_flight_viewer.py`.

Reuse review: adjacent mjlab plotter/overlay/viewer sources are recorded in
`references/spatial-trajectory-mjlab-source-2026-12-14.*`. Viser public
add_plotly/PanelHandle and Plotly public Scatter/Scatter3d/layout APIs are used;
no optional library private API or custom frontend is introduced. Explicit
subplot revisions handle navigation context without changing Viser's client.

## Earlier user-run rerun recovered during inspection

Read-only inspection also finds `outputs/flight-viewer/cpu.EqRnkf/status.tsv`
with overall Passed: backend-state, viewer, flight-panel, headless-play and
sources-unchanged Passed. Logs record 15 backend tests (3.494 s), 12 viewer tests
(1.210 s) and 8 panel tests (0.277 s), all OK. Original evidence is
[archived here](2026-12-14-viewer-prior-rerun/).

That historical run contains no flight-display or spatial-trajectory stage;
its successful original viewer/batch-correction/panel coverage must not be
promoted to acceptance of later layout or Plotly changes. The earlier
cpu.lSE1Pg failure is preserved as a distinct attempt. The assistant did not
rerun either script or comparison; the archived status is user execution
evidence for its recorded source manifest only.

New user command: `bash tests/integration/verify_flight_viewer.sh` after
`uv sync --locked --package jsblab --extra viewer`. Plan CPU/up to 4 GiB RAM,
1–5 minutes after downloads, no training. Output:
`outputs/flight-viewer/cpu.<suffix>/`, including synthetic Plotly JSON fixtures.
Actual browser rendering/navigation is separate TST-388 manual acceptance.
