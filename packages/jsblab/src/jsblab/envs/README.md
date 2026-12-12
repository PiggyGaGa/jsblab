# Environments

`ManagerBasedRlEnv` advances a configured simulation once per control step,
computes task signals, captures the transition, and resets completed rows. Its
public interface uses native PyTorch tensors. The runtime owns the vehicle state,
physics clock, and episode keys.

See the [environment contract](../../../../../requirements/22-jsblab-environment.md).
