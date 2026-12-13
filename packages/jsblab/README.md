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

Optional Viser playback provides a common flight-state/control/systems panel
and reused mjlab history plots, separate from task goals and rewards.
The viewer extra also includes Plotly for independent native Viser 2D/3D
spatial trajectory panels; central attitude stays fixed and attribute histories
remain on an auxiliary page (VIS-011/012, TST-385–388, CHG-077).
See the [viewer guide](../../docs/flight-viewer.md) (VIS-005–007, TST-376–380).

Copied source retains its [Apache 2.0 license](LICENSE.jsblab), original
notices and source attribution. See NOTICE.jsblab for the adaptation boundary.
Traceability: SCP-008/013/014/022/023, ENV-001–007, RL-001/003–009,
TST-233/359–363, CHG-060.
