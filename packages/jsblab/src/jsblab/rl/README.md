# rsl-rl adapter

`RslRlVecEnvWrapper` converts named observation groups to a TensorDict and maps
native termination and truncation to rsl-rl completion and timeout fields. The
adapter exposes the native episode length buffer to the runner.

Set the rsl-rl algorithm class to `jsblab.rl:FinalObservationPPO` to bootstrap
truncations using the value of the final observation.

See the [environment contract](../../../../../requirements/22-jsblab-environment.md).
