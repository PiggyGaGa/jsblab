# Milestone 2 CUDA training completion — 2026-12-13

Later evidence: [CHG-071 policy and continuation review](2026-12-13-policy-acceptance.md)
records Passed user-run inference, matched baseline gates and short continuation.
The Pending statements below describe the earlier completion-only snapshot.

Traceability: SCP-006/010/011/013, RL-001/006/007/009, VAL-005/006/009,
TST-358/363, CHG-069.

The user reports completed training at
`logs/rsl_rl/c172p_track/2026-12-13_17-45-04_milestone2/`.
Read-only inspection finds final `model_299.pt` and `exported/policy.pt` files,
and TensorBoard scalar records through learning iteration 299. The 300-update
training phase is completed; this is not complete Milestone 2 acceptance.

| Recorded item | Value |
| --- | --- |
| Task / device / seed | Jsblab-Heading-C172P / cuda:0 / 42 |
| Environments / rollout / updates | 256 / 24 / 300 |
| Last event | 2026-12-13 19:35:20 UTC+08:00 |
| Final checkpoint / export file sizes | 140,467 / 34,738 bytes |
| Mean episode reward, last record / last ten records | 153.9091 / 154.7390 |
| Mean episode length, last record / last ten records | 299 / 299 |
| Value loss, last record / last ten records | 103.0041 / 25.5395 |
| Mean policy std, last record / last ten records | 0.06574 / 0.06458 |

The selected logged metrics above have no NaN/Inf records. The return and
episode length do not establish task tracking precision or superiority over a
matched zero-action baseline. Value-loss variability remains an observation,
not a diagnosed implementation error. Explicit fault and held-out tracking
reports are still required for acceptance.

[Archived metadata and scalar summary](2026-12-13-training-completed/) include
the run/configuration files and artifact listing. TensorBoard parsing reads a
copied event file using TensorBoard's existing reader; no project module,
policy/checkpoint or simulation was executed/loaded. No tests, inference,
benchmark or continuation were run, and the training process was not modified.

The run began before commit `f760e65`; its tracked Git-diff record and model
identity do not prove that every loaded module matches the later formatted
commit. Preserve this source-version boundary when interpreting execution
evidence.

Remaining acceptance is **Pending user execution**: checkpoint/export inference
on matched settings, zero-action baseline and tracking gate, numerical-fault
checks, and a short continuation from the final checkpoint. Existing
`play`/`train` and `tests/integration/check_tracking_reports.py` provide those
operations without repeating the initial 300-update experiment.
