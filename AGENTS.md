# 仓库协作规则

**Always use `uv run`, not python**.

```sh

# 1. Make changes.

# 2. Type check.
uv run ty check  # Fast
uv run pyright  # More thorough, but slower

# 3. Run tests.
uv run pytest tests/  # Single suite
uv run pytest tests/<test_file>.py  # Specific file

# 4. Format and lint before committing.
uv run ruff format
uv run ruff check --fix
```


The user explicitly established the following constraints for all subsequent work in this repository.
1. Reuse mature implementations wherever possible. Before writing new code, check the standard library, existing dependencies, and reusable components. Write only the code needed where existing options fall short on batched tensor computation, physical semantics, performance, or licensing, and document the rationale. Design the implementation for parallel execution from the outset. Use a more general approach when it better serves the project, even if it differs from the upstream implementation.
2. Keep dependencies simple. Prefer stable public APIs and version ranges that reflect actual compatibility requirements. Avoid private APIs, exact version pins, and excessive version-specific branches. Record the versions actually used and the sources of reference data in experiment records. Keep reproducibility records separate from installation requirements. When a version restriction is necessary, document the evidence and rationale.
3. Run verification only with explicit authorization. For tests, numerical comparisons, benchmarks, training smoke tests, and any other verification that executes project logic, notify the user in advance and provide the scripts, commands, purpose, estimated resource requirements, and output locations. The user runs these checks unless they explicitly authorize the assistant to run them. This constraint helps the user control execution costs and token usage. Notification alone does not grant authorization.
4. Make every change traceable. Associate each requirements, documentation, code, or configuration change with a requirement ID and a test case ID. Update requirements/changes.md and requirements/test.md. Report the actual status as Planned, Pending user execution, Passed, or Failed. Mark a check as Passed only when there is execution evidence. For documentation-only changes, use manual review items and avoid adding executable test scripts.
5. Use mjlab as a reference when architecture, interfaces, or workflows are unclear. Start with the relevant files in the adjacent local directory ../mjlab. Record the reference paths and any differences that affect their applicability, then choose the approach that fits this project’s requirements.
6. Target rsl-rl compatibility for the training interface. Connect the native batched PyTorch environment to rsl-rl’s public VecEnv contract through a thin adapter. Organize dependencies, interfaces, and acceptance criteria around this goal while maintaining a clear internal environment contract. This corresponds to SCP-013, ENV-001, RL-001, ARC-006, and TST-206/218.
7. Start with two packages in one repository. jsbsim_torch is the standalone batched PyTorch simulation backend, and jsblab provides tasks and training environments. The backend must remain independent of jsblab and training frameworks. Support batched execution from the first implementation. Build the general-purpose physics and runtime before integrating specific aircraft models. Reassess whether to split the repository once the interfaces are stable and both packages have independently met their acceptance criteria. This corresponds to SCP-014/015/020, BKE-001–014, DEC-015/016/021, and TST-207/208/219/109.
8. Align the jsbsim-torch release version with the JSBSim porting baseline. Start the port from the latest official JSBSim release at the time of verification. The current jsbsim-torch version is 1.3.3, based on the JSBSim tag v1.3.3. The full upstream commit hash is recorded in the backend’s pyproject.toml under the upstream metadata. Version alignment indicates the porting baseline. Verify compatibility feature by feature, continue to prioritize training, and keep updates from upstream master deliberate.
9. Keep the dependency set minimal. Add dependencies only when needed.
10. Write requirements documents and README files in English. Use English for all requirements documentation and README files in this repository.
11. Track requirement implementation progress separately. Maintain implementation status in a dedicated English-language document under requirements/. Keep implementation progress out of README files.
12. Use each aircraft example to build and validate the reusable framework. Express aircraft and task differences through data, asset registration, and shared configurable components. Add framework behavior for demonstrably reusable capabilities and record the general requirement it serves. This corresponds to SCP-022 and TST-231.
13. Reuse mjlab's applicable functionality, configuration structure, interfaces, and lifecycle, rather than only copying parameter names or implementing reduced replacements. Port reusable source with its license and provenance where importing mjlab would bring unrelated backend dependencies. Change behavior only where a documented JSBSim/backend requirement or an already accepted contract needs an adaptation, and identify that requirement and the minimal difference. Consult the adjacent mjlab source before introducing another convention. This corresponds to SCP-008/012/023, the audit in requirements/24-mjlab-reuse-audit.md, and TST-233/359.
14. When adding a task, include an English `docs/tasks/<task-id>.md` and update `docs/tasks/README.md` in the same change. Follow `docs/tasks/TEMPLATE.md` for objectives, inputs and outputs, domain randomization, reward terms and algorithm losses, reset behavior, training run stopping criteria, and task-specific train and play examples. Register independent train and play configurations, default to no episode timeout in play and compare each mode's termination conditions side by side in the guide. Keep the guide synchronized with task changes (SCP-024, ENV-020, TST-422/423).


Commit messages must be written in English, including both the subject and body. This applies to all future commits in this repository. 

