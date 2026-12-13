# jsblab

Compose batched flight tasks using mjlab's configuration, registry, managers
and rsl-rl workflows. `jsbsim_torch` owns aircraft dynamics, control-period
substeps, numerical faults, model data and reset transactions.

Start with the repository [Get started guide](../../docs/get-started.md).
The native environment returns Torch observations, rewards, terminated and
truncated masks, plus transition diagnostics. `extras["final_obs"]` preserves
the pre-reset transition; returned observation snapshots remain owned.

Use `ManagerBasedRlEnv(cfg, device=...)` with registered configuration.
A caller-supplied `ConfiguredSimulation` may be bound with `runtime=...`.
`reset(env_ids=..., options={"state": state})` provides an explicit backend
reset state. Reset events otherwise prepare the backend state candidate.
Only the selected rows reset.

A float32 environment connects to rsl-rl via `RslRlVecEnvWrapper`.
Configuration and manager APIs follow the copied mjlab modules; named flight
controls and flight commands are backend-specific terms.
See the [binding contract](../../requirements/25-copied-mjlab-flight-adaptation.md)
and [verification guide](tests/README.md).

Copied source retains its [Apache 2.0 license](LICENSE.mjlab), original
notices and source attribution. See NOTICE.mjlab for the adaptation boundary.
Traceability: SCP-008/013/014/022/023, ENV-001–007, RL-001/003–009,
TST-233/359–363, CHG-060.
