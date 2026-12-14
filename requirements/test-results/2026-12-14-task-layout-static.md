# Task-family relocation: static maintenance record

Date: 2026-12-14 (Asia/Shanghai). Traceability: ENV-015–017,
SCP-006/008/010–014/022/023, TST-393/394 and CHG-082.

These are static source-maintenance results, not task, controller, training or
checkpoint acceptance. No project module was imported, instantiated or executed.
The existing user-run regression remains Pending user execution; manual review
remains Planned.

## Scope and observations

The three former `tasks/flight` files were tracked and unchanged relative to
HEAD before relocation. Their pre-edit digests are archived in
[the source record](../references/task-layout-2026-12-14.sha256).
Shared configuration and ten MDP definitions were split into basic_control;
registration/configuration is under `config/c172p`. Four future-family
`__init__.py` files contain docstrings only.

| Static check | Result | Evidence and limits |
| --- | --- | --- |
| Relocated definition ASTs | Passed | All 13 function/class definitions match the corresponding definitions in HEAD's three-file layout, excluding source-location attributes. This establishes unchanged definition text/structure, not import/runtime equivalence. |
| Registration loop AST | Passed | The task-ID/experiment loop and its body match HEAD. Imports now resolve through the per-aircraft configuration package; discovery needs user execution. |
| Future-family statements | Passed | Four package entry files contain only a string docstring, with no placeholder registration. |
| Python 3.10 syntax | Passed | Parsed 20 files: 13 basic_control files, four future-package entry files and three changed existing test files. No project import occurred. |
| Formatting | Passed | Ruff format/check reports 20 files already formatted. |
| Scoped lint | Passed | Ruff E4/E7/E9/F/I reports zero remaining findings after fixing two import-order findings. This is not unrestricted whole-repository lint or type checking. |
| Shell syntax / whitespace | Passed | `bash -n tests/integration/verify_mjlab_port.sh` and `git diff --check` succeeded. No runner was executed. |

The one-off AST comparison reads old source via `git show HEAD:<path>`, parses
new source with the standard-library ast module and compares AST dumps. It
does not load project packages or evaluate function/class bodies.

## Tool invocation

Tooling ran through uv with `UV_CACHE_DIR=/tmp/jsblab-uv-cache`,
`--offline --locked --no-sync --package jsblab`. This uses the existing
environment without dependency installation or lockfile edits. The initial uv
editing invocation could not create a lock in the read-only default cache and
exited before running the script; using the temporary cache resolved that.

Formatting/lint scope: the five task-family packages and
`packages/jsblab/tests/test_env.py`, `tests/integration/test_track_task.py`,
`tests/integration/test_train_cli.py`. Commands were `ruff format`,
`ruff check --select E4,E7,E9,F,I --fix` and `ruff format --check` with that
explicit scope. Python through uv was used only for standard-library source
editing and AST inspection, never project logic.

The common registry, recursive importer, backend, runner, dependencies and
training scripts are not modified. Existing test counts/tolerances are retained;
CLI coverage adds configuration/discovery isolation assertions within its
existing three methods. TST-394 runtime checks and prior-checkpoint replay are
not marked Passed by these static results. See
[contract 28](../28-task-organization.md#user-run-verification) for user commands,
resource estimates and artifact locations.
