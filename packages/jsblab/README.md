# jsblab

Build headless, batched flight tasks over a `jsbsim_torch.models.ConfiguredSimulation`.
Pass the runtime and a `jsblab.envs.ManagerBasedRlEnvCfg` to
`jsblab.envs.ManagerBasedRlEnv`. Configure named observation groups, rewards, and
termination terms with `jsblab.managers`.

Use `reset(env_ids=..., state=...)` for a subset reset. Each call to `step(actions)`
returns native PyTorch observations, rewards, termination and truncation masks,
and transition diagnostics. Completed environments reset during the same step.
Their final observations are in `extras["final_obs"]`.

Wrap a float32 environment with `jsblab.rl.RslRlVecEnvWrapper` to expose rsl-rl's
`VecEnv` interface and TensorDict observations. The
[environment contract](../../requirements/22-jsblab-environment.md) describes
step order, tensor ownership, and the rsl-rl interface. Ported mjlab code uses the
[Apache 2.0 license](LICENSE.mjlab).

Use the shared uv workspace from the repository root. See the
[workspace guide](../../docs/environment.md) and [CPU checks](tests/README.md).
