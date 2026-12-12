# Managers

Observation, reward, and termination managers evaluate named task terms over the
entire batch. Configure stateless functions or callable classes with optional
per-environment reset hooks.

Observation terms support fixed delays and flattened history. Enable additive
noise per observation group with `jsblab.utils.noise`.

See the [environment contract](../../../../../requirements/22-jsblab-environment.md).
