# Pre-commit static checks — 2026-12-13

Traceability: SCP-008/010/011/014/023, VAL-009, TST-370, CHG-068.

This records static maintenance only. No project module was executed/imported,
and no tests, simulation, training, inference or benchmarks were run. The running
training process was not signaled, restarted or reconfigured.

The workspace does not provide Ruff. Use the existing adjacent
`../mjlab/.venv/bin/ruff` (0.16.1) through `uv run --locked --no-sync` without
installing or changing dependencies. Format only changed/new Python files:
retain the copied mjlab source's two-space indentation under
`packages/jsblab/src/jsblab/`; use four spaces for backend/tests/tools. Target
syntax is Python 3.10, matching the declared minimum runtime.

| Check | Result | Scope |
| --- | --- | --- |
| Ruff formatting check | Passed | 106 flight-package files and 23 other changed/new Python files. |
| Ruff `E4,E7,E9,F` check | Passed | All 129 selected files, with explicit isolated rule selection and Python 3.10 target. |
| Python 3.10 AST syntax parsing | Passed | All 129 selected files; source text parsed without execution/import. |
| Bundled JSBSim SHA256 manifests | Passed | Both jsblab asset_zoo and jsbsim_torch assets, before staging. XML bytes are not formatted; `.gitattributes` preserves them. |
| Git whitespace inspection | Passed | Authored changes; attributes exempt byte-preserved upstream asset/license files and raw archived logs from whitespace normalization/checks. No numerical acceptance is implied. |
| Unrestricted Ruff rule set | Failed | Residual platform/style recommendations, including executable-bit/shebang findings on this filesystem, local timestamp usage and upstream style. No unrestricted-lint-clean claim is made. |
| Runtime regression after cleanup/static fixes | Pending user execution | Historical reports are not relabeled as new passes. |

Only safe automatic fixes were enabled. Manually replace three assigned policy
lambdas with equivalent local functions and move the recorder import to the
flight MDP import block. No intended numerical algorithm, task budget, resume
semantics or running configuration is changed. Runtime behavior still requires
the user-owned regression checks.

The first staged whitespace inspection reported original upstream CRLF/trailing
spacing and raw log formatting. `.gitattributes` explicitly preserves those
bytes and excludes those data/evidence paths from whitespace checks; their
contents are not rewritten to satisfy a style check.

The [pre-commit source manifest](../references/jsblab-precommit-source-2026-12-13.sha256)
captures the resulting jsblab source/test/script and workspace metadata. The
earlier CHG-066 source comparisons remain historical observations made before
these formatting/lint edits. Original execution evidence/manifests remain
unchanged; do not apply their byte-identity statements to this later revision.

The commit includes accumulated aircraft/backend, copied-framework adaptation,
cleanup, documentation and archived evidence. Ignored training logs, model
weights, analysis outputs, environments and third-party checkouts remain local.
