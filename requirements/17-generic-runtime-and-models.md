# Generic runtime, propulsion, and model assembly

CHG-022 follows the user's instruction to implement functionality first and defer new test scripts and execution. Track implementation and verification in [implementation-status.md](implementation-status.md), separately from README files. This contract introduces no dependency, aircraft, task, or training adapter.

## Requirements

| ID | Layer / priority | Required subset | Verification |
| --- | --- | --- | --- |
| BKE-020 | L2 / P0 | Batched streams determined by stable identity, seed, stream, episode and explicit counter, without global RNG or environment loops. | TST-320 |
| BKE-021 | L1 / P0 | Steady NED wind, horizontal power-law shear, cosine gusts, explicit Gaussian OU memory and pure environment sampling. | TST-321 |
| BKE-022 | L1 / P0 | Point velocity, rotational inflow, local wind, Mach and normalized angular rates. | TST-322 |
| BKE-023 | L1 / P0 | Fixed-axis axisymmetric rotor dynamics, drive/load torque, body angular momentum and an explicit inertia convention. | TST-323 |
| BKE-024 | L1/L2 / P0 | Explicit sampled memory, integer-step period/phase, held outputs, filters/PID/delay/nonlinear helpers, reset, fault handling and replay. | TST-324/325 |
| BKE-025 | L1/L2 / P0 | Strict SI dictionary/JSON assembly, named signals, validated writable parameters and combined checkpoints. | TST-326/327 |
| BKE-026 | L1 / P0 | Complete named initial memory, Euler initialization and attributed offline initial/trim-result ingestion; reuse upstream offline solvers. | TST-328 |

Related subsets: NUM-002–008, FDM-003–009/011/013, SIM-001–008/011, BKE-003/006/008/013/014/016–018, SCP-008–012/017/020 and VAL-001–003/009/011. Manual review: TST-223. Decision: DEC-025. These subsets do not imply complete JSBSim compatibility.

## Random streams and sampled state

`sim/random.py` provides CounterRandom using the mature Philox4x32-10 core through public Torch integer operations. Sixteen-bit multiplication limbs avoid relying on signed-int64 overflow. Project-specific code supplies batched identity/counter layout. No private RNG operators, global seed changes or per-environment Python generators are used.

- Seed: integer [0,2^63). Identities: unique uint32-range int64 `[N]`.
- uniform/normal accept nonnegative int64 counters `[N]`, positive width, uint32 stream and optional uint32-range int64 episodes `[N]`. Output: `[N,width]`, same device, explicit float32/float64. Invalid counter/episode values yield NaN; structural errors raise.
- Counter words encode sample low/high words, block number and identity. Stream mixes into the low seed key; episode into the high key. No hidden cursor exists. Reorder identities, counters and episodes together to preserve each environment's sequence.
- Uniform values contain 32 random bits, converted into (0,1); float32 upper rounding is explicitly clamped. Normals use Box–Muller. Identical inputs repeat values. Use distinct stream IDs for unrelated processes, including independent uniform/normal draws.
- This layout does not promise torch.rand/native JSBSim sequence equivalence. Known-answer, statistical and device checks remain necessary. CounterRandom.state_dict records fixed seed/identities; callers must also preserve their explicit counters/episodes.

`SampledComponent` and `SampledContext` in `sim/composition.py` store named memory inside the common `[N,13+S]` state with zero continuous derivative. Before each physics substep, update when `ticks % period_steps == phase_steps`, then hold during all RK4 stages. Period is positive, phase is in `[0,period)`, and interval is period times physics_dt.

All sampled components read the same pre-update state: same-tick connections see previous held outputs, without implicit list-order feedthrough. Callbacks may calculate candidates even for non-due/faulted rows and must remain pure and row-independent. Only due rows contribute. Nonfinite candidates latch FAULT_MODEL. Invalid inputs or RK candidates roll back the entire substep, including sampled memory. Existing reset/state/ticks snapshots cover this history; continuous-only composites skip the sampled path.

Base Simulation snapshots remain v1. Composite identity additionally binds sampled periods/phases; continuous-only identity is retained. physics_steps returns an owned copy and env_indices provides cold-path validation. Continuous callbacks must not run discrete advance, mutate parameters/episodes or own hidden RNG cursors.

## Wind and flight quantities

`dynamics/wind.py` defines:

- WindField: finite `[N,3]` NED velocity; optional `[N]` reference_height/exponent/minimum_height scale horizontal wind by a power law, retaining vertical wind. Require reference height positive, exponent nonnegative and `0<minimum_height<=reference_height`. Heights are AGL metres; below-ground/nonfinite queries yield NaN.
- CosineGust: NED amplitude vector, absolute start, positive rise/fall and nonnegative hold/start. Cosine ramps surround the plateau; contribution is zero outside the event. No internal clock or implicit direction transform.
- GaussianGust: caller-owned `[N,3]` memory, positive tau, nonnegative stationary sigma, external normal innovation z. Transition: `a=exp(-dt/tau)`, `x_next=a*x+sigma*sqrt(1-a²)*z`. This is OU disturbance, not Dryden/von Karman/MIL compatibility.

OU dt may be a nonnegative scalar or `[N]` tensor; zero is identity. Assembly preserves initial wind at tick zero, uses actual elapsed time for the first nonzero phase, then full periods. Zero initial memory is nonstationary; callers explicitly supply stationary initial wind when needed.

`dynamics/auxiliary.py` supplies FlightEnvironment with per-environment origin/terrain MSL heights, existing atmosphere profile and wind/gust composition. Pure stage samples expose atmosphere, AirData, Mach, ground velocity and AGL. point_air_velocity computes `V_CG + omega × (point-CG) - wind_at_point` for FRD/SI `[N,K,3]` points. normalized_rates computes `[p*b,q*c,r*b]/(2V)`, flags low speed and returns zero there, retaining NaN for invalid/nonfinite inputs.

Dynamic propellers sample wind at their own positions and add held Gaussian wind; density uses the CG sample. Spatial turbulence and rotor-wake interaction are outside this subset. Physical origins are separate from display offsets between independent environments.

## Propulsion and angular momentum

`dynamics/shaft.py` reuses existing Propeller CT/CP loads. DynamicPropeller stores signed absolute axial speed, not relative rotor speed:

`nu = axis·omega_body + spin*Omega_relative`

`nu_dot = spin*(T_drive-Q_aero)/J_axis`

Axial momentum is `h=J_axis*nu*axis`. Body moment includes the thrust lever arm and `-spin*T_drive*axis - omega_body×h`. Shaft acceleration and aerodynamic reaction are accounted for together; do not add another fixed-RPM wrench for that rotor. Existing rigid_body handles `omega×I*omega` for the carrier part.

**Carrier inertia includes rotor transverse inertia and excludes each axial `J*axis*axis^T`.** carrier_mass_properties converts locked inertia by subtracting those terms once; existing mass/inertia checks validate the result. Assembly requires explicit locked/carrier convention. This covers fixed-axis axisymmetric rotors, not moving axes, flapping or asymmetric rotors.

TorqueSpeedDrive is a calibrated envelope `stall*clamp(command,0,1)*clamp(1-Omega/no_load,0,1)`, not FGElectric or a complete electrical motor. Mechanical drive power is `T_drive*Omega_relative`; battery power, efficiency and regeneration are not inferred. Other drive laws can use public pure component APIs.

Existing Propeller forward-inflow/positive-rotation limits remain. Stopped propellers in forward inflow, windmilling/reverse, variable pitch and gearboxes remain unsupported. Out-of-envelope integration yields invalid loads rather than silent speed projection. Momentum/energy and multi-rotor sign checks are required before numerical acceptance.

## Control helpers

All `dynamics/systems.py` memory is caller-owned:

| Interface | Configuration / state | Semantics |
| --- | --- | --- |
| LinearStateSpace | A `[N,S,S]`, B `[N,S,A]`, C `[N,O,S]`, D `[N,O,A]` | Pure `dx=A*x+B*u`, `y=C*x+D*u`. |
| discretize | Positive dt; zoh or bilinear | Cold-path Torch matrix_exp/solve, augmented ZOH or bilinear A/B/C/D conversion. |
| DiscreteLinearSystem.advance | Explicit x and u | Return x_next and pre-transition `y=C*x+D*u`; assembly stores `[x_next,held_y]`. |
| PIDController | `[N,A]` gains, derivative tau and limits | Filtered finite-difference derivative, conditional-integration anti-windup; history is previous error, integral and filtered derivative, plus assembled held output. Initial error history controls derivative kick. |
| DelayLine | Width, nonnegative delay_steps | Return oldest history, insert new input. Explicit prefill; no automatic first-frame backfill. Zero delay is feedthrough, still sampled/held by assembly. |
| deadband / hysteresis | Tensor parameters, explicit previous output | Continuous dead zone and Schmitt relay helpers, with broadcasting and invalid-input diagnostics. |

These do not claim complete FGFilter/FGPID initialization, integration choices, clipping, XML or failure-chain equivalence. Fixed configuration is copied at construction; history follows runtime lifecycle. These helpers do not constitute an autopilot.

## Assembly, parameters and checkpoints

Public entries: `jsbsim_torch.models.build_simulation(spec,num_envs,...)` and `simulation_from_file(path,num_envs,...)`. Required root fields: format=`generic-flight-model/v1`, units=`SI`, model_id, controls, mass and components. Optional: environment/parameters/functions/seed/identities. Defaults: ISA, zero steady wind and MSL origin/terrain, no functions/writable parameters, seed zero, arange identities. JSON data only; no executable loading. Unknown fields/kinds raise.

controls is an ordered name/width mapping. mass requires mass/cg/inertia/inertia_convention. Shared values use trailing shapes; batched values add N. No implicit unit conversion occurs.

| kind | Required fields beyond name/kind | Memory / output |
| --- | --- | --- |
| actuator | width/tau/lower/upper/rate/command | Continuous physical actuator state. |
| point_loads | axes/points/thrust; optional axial_moments | Static force geometry, no extra memory. |
| aerodynamics | area/lengths/reference_point/force_coefficients/moment_coefficients | Existing coefficient-to-wrench boundary. |
| dynamic_propeller | diameter/axis/location/spin/inertia/ct/cp/stall_torque/no_load_speed/command | Absolute axial-speed state, relative-speed output. ct/cp contain rows/values. |
| gaussian_wind | tau/sigma/stream | Three OU states; distinct stream per component. |
| filter | a/b/c/d/input; optional method | S+O sampled memory, including held output. |
| pid | width/kp/ki/kd/derivative_tau/lower/upper/error | 4*width memory; final width is held output. |
| delay | width/delay_steps/input | `(delay_steps+1)*width` memory; final width is held output. |
| point_contact | points/stiffness/damping/friction/slip_speed/surface | Zero-memory compliant point/skid loads; exact schema and plane coordinates in [contract 19](19-generic-ground-contact.md), BKE-027–029/TST-330–332/CHG-026. |

Sampled kinds accept period_steps/phase_steps, default 1/0. References: `control/name`, `system/name` (complete memory), `output/name`, `parameter/name`, `state/position_ned|velocity_body|quaternion|omega_body`, `flight/airspeed|alpha|beta|dynamic_pressure|density|mach|air_velocity_body`, and `function/name`. Validate widths during construction; vector inputs may be equal-length lists of scalar references.

functions contains existing `<functions>` XML and exact external-property bindings to scalar signals. External bindings cannot reference function outputs again; FunctionGraph sorts internal dependencies. Component outputs come from state/held values or axial-speed conversion, avoiding implicit algebraic feedthrough loops. Complete fdm_config/property-tree import is outside scope.

parameters maps names to `{shape:[trailing dimensions],value:shared-or-batched data}`. BatchedParameters offers read-only views by contract, complete-candidate validators and transactional commit. Assembly supports parameter signals and actuator tau/lower/upper/rate references. It reuses FirstOrderActuatorBank for cold-path domain checks, reading current parameter storage during evaluation.

ConfiguredSimulation.configure_parameters changes only selected reset-boundary rows with zero ticks/faults. Geometry, matrices and other fixed configuration require rebuilding. Mass uses Simulation.configure_mass, retaining the carrier convention. Sampling distributions/curricula/action transformations remain upper-layer choices.

CHG-035 extends this schema with optional root fuel, explicit co-moving-removal semantics and fuel/mass signal groups; [contract 21](21-fuel-and-variable-mass.md) defines exact fields and default/explicit initial-state precedence. With fuel present, configure_mass changes dry carrier parameters at reset boundaries; gross properties are derived at every RK stage from common-state contents. Traceability: BKE-030–032, TST-227/335–338. No-flight-refill/slosh/engine-consumption coupling is implied.

ConfiguredSimulation wraps step/reset/sample_environment/state_dict/load_state_dict. Reset increments episodes only for selected environments and resets common memory; `advance_random=False` replays the same episode. `configured-simulation/v1` checkpoints include base simulation, writable parameters and episodes. Validate parameters/episodes before Simulation's transactional validation/commit. Save this combined record when external fields matter; base `.simulation.state_dict()` alone omits them.

Model identity binds explicit model_id, normalized config digest, ordered controls, state layout and schedule. File reading rejects duplicate JSON keys/nonstandard numbers. Separate builds own separate parameters/episodes, without a global RNG. Repeated pure function/environment evaluation has not been profiled.

An abstract configuration is provided in [generic-model.json](../docs/examples/generic-model.json), covering a force actuator, point load, editable time constant and held OU wind. It is not aircraft data or a test result; wind is exposed through environment sampling and does not alter this purely commanded point force. Construction example, not executed:

```python
from jsbsim_torch import SimulationConfig
from jsbsim_torch.models import simulation_from_file

runtime = simulation_from_file("docs/examples/generic-model.json", 32,
                               config=SimulationConfig(.005, 4))
```

## Initialization and offline trim results

`models/initialization.py` provides state_from_euler (SI/radians) and InitialStateRecord.from_file. Every nonzero named slice requires explicit memory, including rotor/controller/delay history. Assembly accepts initial_state or initial_file, not both. Defaults are zero position/velocity/systems and identity attitude, not a trim result.

Exact record fields: format=`jsbsim-torch/initial-state-v1`, coordinates=`fixed-ned-frd/wxyz/si`, matching final model_id, provenance and state. Provenance requires nonempty source/sha256/license/upstream_commit; SHA-256 is 64 lowercase hex digits. User data can explicitly label upstream provenance not applicable. State requires position_ned/velocity_body/quaternion/omega_body/systems. Numeric `[1,width]` broadcasts to N, or `[N,width]` is accepted. systems exactly matches nonzero names; require finite values and already normalized quaternions. Record the complete input-file digest separately.

This consumes converted SI/local-frame results, not arbitrary native output, and does not prove trim convergence. Native solving, global-coordinate conversion and automatic native export into this schema are not implemented here. Reuse upstream offline tools and retain conversion provenance. Initialize dynamic rotors using `nu=axis·omega+spin*Omega_relative`.

## Sources and verification boundary

Static reads use JSBSim v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713`: FGWinds.cpp, FGFilter.cpp, FGElectric.cpp, FGPropeller.cpp and FGAuxiliary.cpp under src/models. They inform responsibilities/equations/envelopes, not complete equivalence. No third-party checkout was switched.

Local mjlab reads: utils/random.py, utils/buffers/delay_buffer.py and sim/randomization.py. Lifecycle ideas apply; global seeding/Warp, object-owned history and MuJoCo field expansion are not directly reusable as this backend's hot path. Philox constants/round structure were checked in installed Torch's ATen/core/PhiloxRNGEngine.h, which cites Random123. Runtime does not depend on that internal header/operator. Other reuse includes existing RK4/mass/tables/loads, Torch matrix_exp/solve/searchsorted/broadcasting and standard-library JSON/dataclass/hashlib.

TST-223 is implementation manual review. Following the original CHG-022 deferral, CHG-023 supplies 74 methods for TST-320–328 and runner TST-329. RNG known answers/distributions, wind/OU analysis, point flow, rotor momentum/work, controls, sampled rollback, parameter transactions, assembly/checkpoints and initial-state validation are specified in [verification contract 18](18-generic-verification.md). TST-224 reviews that delivery. Actual user results and subsequent fixture corrections are tracked in [test.md](test.md) and [implementation-status.md](implementation-status.md), rather than inferred from script availability.

CHG-023 originally delivered 190 discovery methods; CHG-026 adds 24 contact methods, and CHG-035 adds 31 fuel/mass methods for 245 total. None were run by the assistant. Contract 19 adds translating-plane point contact; contract 21 adds fixed-distribution co-moving fuel removal. Complete wheel/contact constraints, slosh/arbitrary mass transfer, global Earth, complete engines/system XML, Dryden turbulence, compile/multi-GPU, aircraft and training environments remain later scope. Actual native/device/isolated/performance evidence and revision-specific regression status remain in the separate ledger.
