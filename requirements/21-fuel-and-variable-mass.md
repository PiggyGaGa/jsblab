# Fuel, variable mass and moving instantaneous CG

CHG-035 / DEC-027 introduces a generic fixed-distribution fuel-removal subset of FDM-010. This increment has no aircraft, engine-specific fuel law, new dependency or training interface. Implementation and verification progress belong in [implementation-status.md](implementation-status.md).

## Requirements

| ID | Layer / priority | Required subset | Verification |
| --- | --- | --- | --- |
| BKE-030 | L1 / P1 | Batched independent reservoirs with capacity/unusable fuel, explicit kg contents, held kg/s demand, bounded actual consumption, shortage diagnostics and pure bounded cold refill. | TST-335 |
| BKE-031 | L1 / P1 | Gross mass, instantaneous CG, full inertia and their rates from dry properties plus fixed-location/fixed-specific-inertia fuel; co-moving open-system equations and CG-label kinematics. | TST-336 |
| BKE-032 | L1/L2 / P1 | Common-state fuel/rates, per-substep demand preparation, RK-stage properties, atomic rollback/reset/checkpoint, current-CG loads, owned readouts and strict declarative assembly. | TST-337/338 |

Related: FDM-001/002/005/007/008/010, NUM-002–008, SIM-001–008/011, BKE-013/016/018/025/026, SCP-006/008–011/017/020, VAL-001/003/009/011. TST-227 is manual review of physical assumptions, lifecycle, scope, reuse, sources and verification delivery. This subset does not implement every fuel/variable-mass behavior in JSBSim.

## Physical contract

Use SI and one fixed body FRD datum in a nonrotating local NED frame. The base MassProperties describes **dry carrier** mass, CG and inertia, including tank structure. Add fuel once. With declared rotors, retain the existing locked-to-carrier axial-inertia conversion on dry properties before adding fuel.

Each reservoir has a fixed body location r_k and fixed specific intrinsic inertia S_k in m^2 about its own centroid. Its intrinsic inertia is m_k*S_k. Zero S_k represents a point reservoir; positive-semidefinite physical tensors permit a distributed approximation. Unusable contents remain physical fuel mass/inertia. Unequal consumption moves the total CG even though no reservoir location changes.

Removed material is co-moving with the local rigid-body velocity field, with no additional relative outlet velocity. Its prescribed mass loss is distributed consistently with that reservoir's centroid and specific inertia. This is an explicit open-system idealization, not a pipeline/nozzle or slosh solution. There is no automatic fuel-density conversion, routing, crossfeed, internal transfer, refueling during flight, fill-level-dependent centroid, shrinking geometry, jet damping, fuel temperature or combustion/thrust relationship. Commands to an engine must supply their own calibrated demand and thrust law. Shortage limits fuel consumption; it does not silently scale propulsion output.

### Aggregate properties and rates

Include the dry body as a constant component and fuel as variable components:

```text
M = m_dry + sum(m_k)
c = (m_dry*c_dry + sum(m_k*r_k))/M
I = I_dry + m_dry*P(c_dry-c) + sum(m_k*(S_k+P(r_k-c)))
P(a) = (a dot a)*identity - a*a^T
m_k_dot = -q_k
M_dot = -sum(q_k)
c_dot = -sum(q_k*(r_k-c))/M
I_dot = -sum(q_k*(S_k+P(r_k-c)))
```

The c_dot transport terms in I_dot cancel because the complete mass first moment about CG is zero. Reuse the same parallel-axis kernel as cold mass composition; do not construct validated MassProperties or run eigensolves/host checks at every RK stage. Cold configuration validates dry positive inertia and fuel specific positive-semidefinite inertia. Nonnegative fuel then gives mathematically positive gross inertia; numeric overflow/domain failure is still reported and quarantined.

### State and momentum convention

FlightState.position_ned is the instantaneous CG position. Let V be velocity_body, the rigid material velocity field evaluated at c, equivalent to the mass-weighted material velocity. At a body point r, its material velocity is `V+omega cross (r-c)`. Since c is a moving label within the body, CG position derivative differs from R*V:

```text
position_CG_dot = R*(V+c_dot)
V_dot = F/M + R^T*g - omega cross V + omega cross c_dot
omega_dot = solve(I, torque_CG - omega cross (I*omega))
```

Uniform gravity uses the current mass. F and torque_CG are the existing external non-gravity wrench, including explicit propeller reactions where configured. Quaternions retain their existing Hamilton/wxyz integration.

For this co-moving-removal model, outflow carries angular momentum flux I_dot*omega. It cancels the same inertia-rate term in the derivative of I*omega; adding a standalone `-I_dot*omega` torque would produce artificial spin-up. Linear momentum flux similarly supplies the `omega cross c_dot` term. TST-336 checks linear/angular open-system balances explicitly; this equation must not be reused for arbitrary internal payload motion, slosh or a different exhaust distribution without deriving their fluxes/relative momentum.

This convention also ensures body-datum kinematics are consistent: `position_datum=position_CG-R*c`, whose derivative is the material datum velocity `R*(V-omega cross c)`. Depleting an off-center tank can change the instantaneous CG position without translating a stationary datum. Constant fuel/no-flow reduces to the existing fixed-mass equations.

## Public components and readouts

`dynamics/fuel.py` supplies FuelTankBank; all fixed configuration is finite, same device/dtype and copied. capacity/unusable are `[N,K]` kg, locations `[N,K,3]` m and specific_inertia `[N,K,3,3]` m^2. N,K are positive, capacity>0, 0<=unusable<=capacity. Specific inertia is symmetric within the same relative roundoff convention as mass composition, positive semidefinite and satisfies principal-moment triangle inequalities. Contents may start below unusable but cannot be consumed further.

| API | Behavior |
| --- | --- |
| limit_flow(contents, requested_rate, dt) | Nonnegative finite requested kg/s, positive finite scalar dt; q=min(request, max(contents-unusable,0)/dt). Return FuelFlow(rate,starved,valid), with per-tank shortage and per-environment validity. |
| refill(contents, amount) | Pure cold/reset helper: accept min(nonnegative kg amount, remaining capacity), return new contents, accepted/rejected mass and validity. Does not mutate state or model flight inflow momentum. |
| sample_mass(contents, held_rate, base) | Pure MassPropertiesSample: mass/cg_body/inertia, cg_dot/mass_dot/inertia_dot and per-row validity. |
| valid_contents | Strict cold validation for finite contents in [0,capacity]. |
| canonical_contents | Allow only 16*dtype-eps*capacity stage roundoff at zero/capacity; larger excursions yield NaN by row. |

Structural errors raise. Invalid numeric/domain inputs invalidate the complete environment's result, preserving NaN and explicit false validity rather than silently creating fuel or clipping negative demand. No per-environment Python loops or global state are introduced. Fixed-parameter property readers and result tensors own their data.

MassPropertiesSample is a stage-provider contract, not an alternate unvalidated user-configuration constructor. Its safe(base) supplies finite fallback numbers only so invalid rows can be quarantined; validity remains false. Public readouts retain NaN diagnostics. Only providers enforcing the declared physical assumptions may supply this type to the rigid-body branch.

Simulation.mass_properties() returns an owned validated **current gross** copy; base_mass_properties() returns the owned dry carrier values for fuel models (total fixed values otherwise). read_mass_sample() returns owned gross tensors/rates/validity, including zero rates for fixed-mass models. configure_mass remains a reset-boundary **base-parameter** update; automatic stage gross recomputation is a separate mechanism. Do not include fuel in both the base and reservoir state.

Simulation.refresh() adds cg_dot_body and cg_position_velocity_ned. Its existing velocity_ned remains R*V, the material velocity field at CG. FlightEnvironment.sample optionally accepts cg_dot_body; FlightSample exposes the same distinction between ground_velocity_ned and cg_position_velocity_ned. ConfiguredSimulation supplies the current mass sample automatically. Air/point-flow calculations continue to use actual material velocities, not the CG label speed. A direct variable-mass rigid_body.derivative call requires a MassPropertiesSample; a gross MassProperties alone has no rates and selects the constant-mass equations.

## Runtime lifecycle

`sim/fuel.py` supplies FuelMassDynamics, a CompositeDynamics extension. It adds one named continuous slice `[contents K, held actual rate K]` to the common FlightState; there is no second state or mutable mass cache. Fixed bank geometry and callbacks belong to the model. Custom callers must include all such configuration in model_id; assembly hashes it automatically.

Each physics substep follows this order:

1. Sanitize invalid controls using the existing fault contract. Pure prepare_step samples fuel demand from the previous state/outputs and limits it for that substep's dt. Update held rate only in a candidate state.
2. Existing sampled controllers update from the common prepared state at their declared periods/phases. They see the prepared fuel rate; fuel demand does not see their new same-tick output. No component-list-order feedthrough is introduced.
3. Every RK stage recomputes gross properties and c_dot from that stage's contents/held rates. All continuous loads receive the same effective stage mass/CG. Contents derivative is -held rate; held rate has zero derivative.
4. finalize_step canonicalizes only declared numeric roundoff at zero/capacity and, for consuming reservoirs, at unusable fuel. A depletion endpoint clears held rate. Large excursions remain invalid. This finalization is part of the same transaction.
5. Any control, preparation, sampled, force, mass or integrator failure rolls back the entire row: body, fuel, held rates, other memory and clock. Healthy rows continue; reset is required to recover a latched fault.

Rate capping spreads a final shortage over the remaining substep, giving an exact bounded mass budget for held demand rather than resolving a separate within-step fuel-exhaustion event. Demand varies only at physics boundaries; reduce physics_dt for rapidly changing fuel commands. Roundoff correction is bounded by 16*dtype-eps*capacity and is not a general mass projection or hidden leak.

Construction, reset and load validate strict contents/held-rate/model domains before committing. Indexed reset validates a complete candidate and preserves unselected rows. Refill a copied initial/reset state and explicitly initialize held rates; reset defines a new initial condition, not a momentum-conserving in-flight refueling event. State snapshots preserve fuel and held rates in the existing named common memory. Base snapshot mass/cg/inertia fields are dry carrier values for fuel models; model identity binds that convention and geometry. Snapshot v1/configured-simulation v1 schemas remain unchanged. Dynamic gross properties are recomputed on restore, with no stale CG cache.

The optional hooks sample_mass, prepare_step, finalize_step and validate_state apply only to models implementing them. Fixed-mass models keep their original physical equations and APIs. Shared runtime changes require regression; previous passes do not establish correctness of this revision.

## Strict assembly

generic-flight-model/v1 adds optional root `fuel`. All fields below are required; additional fields are rejected:

```json
{
  "name": "tanks",
  "flow_model": "co-moving-removal",
  "capacity": [4.0, 4.0],
  "unusable": [0.1, 0.1],
  "locations": [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]],
  "specific_inertia": [
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
  ],
  "initial": [1.0, 2.0],
  "demand": "control/burn"
}
```

This fragment is the value of the root fuel key, not a component or aircraft. K is inferred from locations. Shared trailing shapes are shown; adding leading N gives per-environment values with fixed K/topology. Require explicit co-moving-removal acknowledgement. The root mass record is dry when fuel is present; locked/carrier convention retains its rotor meaning. Tank dry structure must already be included there.

Declare a K-wide burn control, signal, or scalar-reference list. Existing bind/function validation checks width and name. Added references: fuel/contents `[N,K]`, fuel/rate `[N,K]`, mass/mass `[N,1]` and mass/cg `[N,3]`. Fuel rates are physical kg/s, not normalized policy actions. The root fuel name cannot collide with another component name. There is no arbitrary expression loading or hidden engine-to-tank allocation.

Absent an explicit initial_state/initial_file, initialize contents from initial and held rates to zero. Explicit initial state/file takes precedence and must contain the complete named 2*K slice, including rates, satisfying domain validation. Geometry, capacity, reserve and specific inertia are fixed configuration; rebuild to change them. No extra writable-parameter channel is added.

## References and reuse

Static local JSBSim reads use FGTank.cpp ResetToIC/GetXYZ/Drain/Fill/CalculateInertias and FGMassBalance.cpp Run. Local HEAD is `7a99f438711842fc86231ab6e3be37e184359b73`; clean baseline-equivalent blobs are FGTank.cpp `2f40e8328632b6c9c0abbc7750993830ba4cbc3d` and FGMassBalance.cpp `6718243173d821dcf6efcd33dd6ffb649b832052`, matching v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713`. No checkout switch or third-party edit occurred.

Reuse responsibilities: finite capacity/unusable fuel, dry+fuel first moments and parallel-axis inertia. Deliberate differences: kg/SI instead of native weight units, fixed component distributions, explicit common-state demand and continuous CG-label kinematics. Native fill-dependent centroid, solid grains/shrinking geometry, scheduling and grounded location nudges are not reproduced. Existing native export covers other modules; it does not validate this fuel increment or FGTank equivalence.

Local mjlab reference: ../mjlab/src/mjlab/sim/randomization.py, expand_model_fields. It supports per-world model-field ownership using Warp/MuJoCo arrays, not open-system fuel conservation. Reuse the separation of per-environment parameters/state, not its engine-specific storage. Mature reused mechanisms here are Torch tensor/eigensolve/solve_ex operations, existing mass/parallel-axis kernel, quaternion/point-flow/wrench logic, StateLayout/CompositeDynamics, strict JSON/function binding and Simulation fault/reset/snapshot transactions. No new dependency, private Torch API, package pin or standalone integration engine is introduced.

## User-run verification

| Test | File | Methods | Independent checks |
| --- | --- | --- | --- |
| TST-335 | test_fuel.py | 8 | Hand-computed rate caps, unavailable reserve, shortage, refill accepted/rejected conservation, roundoff budget, ownership, invalid rows/geometry, dtype and batch. |
| TST-336 | test_dynamic_mass.py | 7 | Known mass/CG/inertia/rates, intrinsic inertia, independent finite differences, linear/angular flux balance, moving-label kinematics, exact no-flow reduction, datum/dtype/batch and diagnostics. |
| TST-337 | test_fuel_simulation.py | 9 | Stationary-datum CG relabeling, logarithmic force/torque response, fuel exhaustion/reserve, demand clock, rollback, partial reset/replay, invalid reset/checkpoint and owned gross/base/rate readers. |
| TST-338 | test_fuel_assembly.py | 7 | Initial fuel and dry/gross convention, current-CG forces, per-row contents, derived velocities, fuel/mass/function signals, combined checkpoints/identity, explicit initial-state precedence, schema rejection and float32 batch. |

31 methods are added. Full discovery becomes **245** (214 previous +31); generic selection becomes **129 in sixteen files**. Counts are static, not execution evidence. No scripts were run by the assistant.

Analytical float64 checks generally use 1e-10 absolute/relative tolerance; intrinsic-inertia central differences and integrated fuel/mass logarithmic responses allow 2e-10 absolute. Float32 scalar reservoir/mass checks use approximately 1e-6; assembled state uses atol=2e-6/rtol=1e-6. Test scripts specify their thresholds. Central-difference h=1e-5 is a diagnostic independent of the implemented rate expressions. Co-moving flux balance tests include non-principal angular velocity and an external wrench. The force/torque cases use M or axial I = 4-0.5*t, so velocity/rate equals `2*log(4/(4-0.5*t))`; zero-load datum position supplies a separate moving-CG check. No tolerance is widened to obtain a pass.

From the repository root, first run the new 31 methods:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module fuel dynamic_mass fuel_simulation fuel_assembly --output-dir outputs/backend-tests/fuel-cpu
```

Then shared-kernel/runtime/assembly regression (245 methods):

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --output-dir outputs/backend-tests/fuel-regression-cpu
```

Each directory receives tests.log and summary.json with real environment, IDs/results, source hashes and resources. Unmeasured estimate: seconds to a few minutes on CPU, around 1 GB RAM including Torch; new cases use tiny batches and a few hundred total substeps. No native build/network or training is invoked. CUDA is opt-in after CPU succeeds:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --device cuda:0 --output-dir outputs/backend-tests/fuel-regression-cuda-0
```

Estimated 1–3 GB CUDA context/libraries plus allocations, environment-dependent runtime. This full run includes the new 31 methods; no additional duplicate targeted CUDA run is required. For shared constant-mass native regression, reuse the same generated reference and four commands in workflow 20, selecting fresh report output names. Previous native-matrix passes identify the previous source snapshot; no new fuel native parity is inferred from them or from rerunning the unchanged native cases.

For the shared constant-mass native regression, after full CPU/CUDA tests pass, run the existing comparator with fresh paths (seconds to tens of seconds each, around 1 GB host RAM and 1–3 GB CUDA context/libraries for CUDA cells):

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/fuel-regression-cpu-f64.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float64 --output outputs/native-reference/fuel-regression-cuda-0-f64.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float32 --output outputs/native-reference/fuel-regression-cpu-f32.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float32 --output outputs/native-reference/fuel-regression-cuda-0-f32.json
```

Require the same 12 native metrics/reference digest and original precision-specific tolerances in each. New fuel analytics are covered separately by TST-335–338; no native fuel parity is inferred from these old reference cases. The coupled sampled-controller cases check preparation timing and rollback alongside fuel memory. Choose dtype/geometry scales that numerically resolve dry and fuel inertias; finite stage checks do not certify a bounded condition number.

Actual new-method, full-regression and native-regression results are tracked separately in [the ledger](implementation-status.md) and [test index](test.md); CHG-036 archives the first targeted/full CPU evidence. Commands and static method counts do not establish unexecuted device/native acceptance. Manual TST-227 remains Pending user review. Slosh, changing within-tank geometry, continuous flight refueling, mass transfer/internal relative motion, nozzle/exhaust momentum and complete FGTank/FGMassBalance native parity remain later work.
