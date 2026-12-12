# Cross-package acceptance

`verify_milestone1.sh` runs the generic Milestone 1 checks in three groups.
The CPU group covers the `jsblab` environment, synthetic rsl-rl PPO,
and CPU backend evidence. The CUDA group covers device-specific backend
evidence. The isolated group exercises the backend in an independent uv
environment with the example model and selective reset.

See the [milestone contract](../../requirements/23-generic-milestone.md#user-run-verification)
for commands, prerequisites, resource estimates, evidence paths, and exit
conditions. The user runs these checks.
