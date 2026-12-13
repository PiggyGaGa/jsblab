# Common flight panel static preparation

CHG-073; VIS-005–007, SCP-008/023, TST-376–380. Date: 2026-12-13.

No project module, test, viewer/service, policy, simulation or training was
executed. Existing user-reported basic viewer operation is separate evidence.

| Static operation | Scope / result |
| --- | --- |
| Formatting and scoped Ruff checks | Eleven changed/new Python files: flight viewer/panel/telemetry/config, lazy Viser exports, entity/piston profile, flight actions, play CLI, flight panel/viewer tests. Ruff formatting and `--isolated --select E4,E7,E9,F,I` Passed after formatting/import fixes. No full-repository lint/type-check pass is claimed. |
| Python 3.10 syntax | `ast.parse(..., feature_version=(3, 10))` on those eleven source files under `uv run --locked --no-sync`: Passed; no project import or test discovery. |
| Shell syntax | `bash -n tests/integration/verify_flight_viewer.sh`: Passed; script not executed. |
| License text preservation | Read `HEAD:packages/jsblab/LICENSE.mjlab` using Git and verify that the renamed/current LICENSE.jsblab ends with those original bytes: Passed. Only a project identity/attribution/scope prefix is added; original Apache terms, appendix and mjlab notice remain verbatim. |
| Whitespace | `git diff --check`: Passed for the tracked diff. |

The notice records reuse of mjlab's plotter/overlay lifecycle and the native
physical readback adaptation. Source checkout and file hashes are preserved
under `requirements/references/flight-panel-mjlab-source-2026-12-13.*`.
LICENSE.isaaclab and original source headers are retained. This text inspection
does not establish TST-380 manual notice approval or any legal-compliance result.

No dependency declaration or lockfile update is required for this extension;
it uses the existing optional Viser extra and standard library/core dependencies.
All TST-376–379 runtime/manual panel checks and TST-380 notice review remain
**Pending user execution**. See [the contract](../27-flight-viewer.md) and
[the user-run guide](../../docs/flight-viewer.md).
