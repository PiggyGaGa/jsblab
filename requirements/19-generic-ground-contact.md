# Generic ground contact

CHG-026 / DEC-026 extends the generic backend with local-plane geometry and compliant point/skid loads. No aircraft, task, dependency or training adapter is introduced. Implementation and execution status belong in [implementation-status.md](implementation-status.md).

## Requirements

| ID | Layer / priority | Required subset | Verification |
| --- | --- | --- | --- |
| BKE-027 | L1 / P1 | Batched infinite planes in fixed local NED, signed normal distances, unit outward normals, constant translating geometry and material velocity, pure absolute-time queries. | TST-330 |
| BKE-028 | L1 / P1 | Arbitrary fixed body-datum points, unilateral linear spring/damper loads, regularized isotropic friction, rotational point velocities, current-CG moment transfer and explicit numeric diagnostics. | TST-331 |
| BKE-029 | L1/L2 / P1 | Strict SI contact assembly with per-row parameters; use current mass/CG and RK-stage time, existing fault quarantine, partial reset and snapshot replay without hidden contact memory. | TST-332 |

Related requirements: FDM-001/002/008/012, NUM-002–008, SIM-001–008/011, BKE-013/016/018/025, SCP-006/008–011/017/020, VAL-001/003/009/011. Manual review TST-225 covers this contract, reuse decisions, script coverage and execution boundaries. These subsets do not accept the complete FDM-012 landing-gear requirement.

## Plane geometry

`dynamics/terrain.py` exposes PlaneSurface and PlaneSample. Constructor inputs are float32/float64 tensors `[N,3]` on one device: point_ned, normal_ned and optional velocity_ned (zero by default). Configuration is finite and copied. Normals must be unit length within 64 dtype eps relative/absolute tolerance and point from solid into free space. An ordinary horizontal ground plane in NED uses `[0,0,-1]`.

At absolute seconds `time [N]`, a plane point is `p(t)=p0+v_ground*t`. Query positions have shape `[N,K,3]`, K positive. Distance is `d=(position-p(t)) dot n`: positive in free space, negative in solid. Each environment has its own plane and clock; points share its normal and material translation. Tangential material translation represents a conveyor, while normal translation moves the surface. Planes do not rotate.

PlaneSample returns signed_distance `[N,K]`, normal_ned/velocity_ned `[N,K,3]` and valid `[N,K]`. Results own their data. Nonfinite inputs or computed distances return NaN numeric fields and false validity at the affected query; structural errors raise. No internal time or state is advanced. A zero-velocity plane still requires a finite explicit query time.

The contact surface is explicitly configured in local NED. FlightEnvironment's terrain_altitude controls atmospheric AGL and wind shear separately. There is no implicit conversion between the two. For a horizontal plane at MSL terrain height, set its NED down coordinate to origin_altitude minus terrain_altitude. For slopes/moving surfaces, FlightEnvironment's scalar AGL is not this signed distance.

## Point/skid forces

`dynamics/contact.py` exposes PointContact and ContactResult. Fixed application points use body FRD metres `[N,K,3]`; stiffness (N/m), damping (N*s/m), friction (dimensionless), and slip_speed (m/s) are `[N,K]`. Stiffness and slip_speed must be positive; damping and friction nonnegative. Parameters are copied and treated as immutable. The supplied PlaneSurface must match batch/device/dtype and is also immutable by contract.

For current CG coordinates `cg_body`, compute:

```text
r_body = point_body - cg_body
point_ned = position_CG_ned + R_body_to_ned * r_body
v_relative = R_body_to_ned * (v_CG_body + omega_body cross r_body) - v_ground
v_n = dot(v_relative, n)
v_t = v_relative - v_n*n
penetration = max(-d, 0)
load = max(k*penetration - c*v_n, 0) if d < 0, else 0
force_ned = load*n - mu*load*v_t / hypot(norm(v_t), slip_speed)
```

The same damping coefficient applies during compression and rebound. The unilateral clamp prevents tensile loads. At exact zero distance the force is zero, even with inward velocity. Geometric in_contact is `d<0`, so a rapidly rebounding point can remain geometrically inside with zero load. Friction opposes material-relative slip, is zero at rest and bounded by mu*load. It approximates dynamic friction smoothly; it cannot hold a slope without creep or enforce static sticking. Moving ground can supply inertial mechanical work, even though friction work relative to the surface is nonpositive.

Forces rotate to body axes, act at the configured undeformed points and sum through existing sum_point_forces about the **current** CG. There are no wheel radii, shifted contact patches or separate strut axes. Contact compliance is a force law at those points. Treat geometry and chosen stiffness as a model approximation. Wind never enters ground-relative velocity.

ContactResult includes wrench, signed_distance/penetration/normal_load `[N,K]`, force_body_points/tangent_velocity_ned `[N,K,3]`, in_contact `[N,K]` and valid `[N]`. A numeric defect at any point invalidates that environment's complete wrench and diagnostics with NaN; in_contact is false there and must be interpreted with valid. Structural mismatches raise. Nonfinite inputs remain invalid even when separated or at zero friction. No per-environment Python loops, mutable history, persistent readout cache or random draws occur.

## Assembly and lifecycle

The existing generic-flight-model/v1 schema adds one continuous zero-memory kind, `point_contact`:

```json
{
  "kind": "point_contact",
  "name": "skids",
  "points": [[-0.5, -0.4, 0.2], [-0.5, 0.4, 0.2]],
  "stiffness": [1000.0, 1000.0],
  "damping": [20.0, 20.0],
  "friction": [0.5, 0.5],
  "slip_speed": [0.1, 0.1],
  "surface": {"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, -1.0]}
}
```

This is a component fragment with synthetic parameters, not a complete model or aircraft. All fields shown are required. surface optionally accepts velocity `[3]`; no other fields are accepted. Shared values have the shown trailing shapes; adding leading N supplies per-environment values. Material arrays require `[K]` or `[N,K]`, including K=1; bare scalars are rejected. Surfaces are explicit per component. Geometry/material parameters are fixed after construction; rebuild to change them. Writable parameter signals, brake commands and output/name contact bindings are not provided.

The existing configuration digest binds contact constants to model identity. Evaluation uses the current runtime mass properties and absolute RK-stage time. Existing fault quarantine rolls back state and clock per row for nonfinite loads. No changes are made to the RK4 engine or checkpoint format. Reset preserves the existing absolute-per-environment clock convention: a reset row starts again at time zero, so its plane also returns to p0. Replay restores the clock and regenerates identical plane geometry. External shared-world platform clocks are outside this subset.

## Numerical acceptance and user commands

This is an explicit penalty method. Large stiffness, damping or the low-slip friction slope can require small physics_dt. Resolve all translational/rotational effective contact frequencies, not just control_dt; decreasing slip_speed can increase stiffness in tangential motion. No automatic stable timestep, implicit constraint solve, hard collision, nonpenetration or unconditionally stable touchdown is claimed. RK4's smooth-region order does not extend across contact/clamp transitions.

| Test | File | Methods | Independent expectations |
| --- | --- | --- | --- |
| TST-330 | test_terrain.py | 6 | Hand-computed flat/sloped distances and moving-plane times, owned results, row diagnostics, dtype and malformed geometry. |
| TST-331 | test_contact.py | 9 | Hand-computed normal/friction forces and moments, friction work/bound, moving ground, rotational point flow, frame/datum invariance, row failures, copied parameters, single/batch and float32. |
| TST-332 | test_contact_simulation.py | 9 | Static support, analytical damped oscillator and step halving, low-damping drop/rebound energy/refinement, stage-time translating support, separated ballistic path, partial reset/replay/batch independence, current CG, row overflow quarantine and strict schema/identity. |

Algebraic float64 comparisons use 1e-10 absolute/relative tolerance; float32 static support uses 2e-7 absolute and 1e-6 relative. The fully loaded oscillator has m=1, k=1000, c=20, decay 10 and damped frequency 30 rad/s. dt=0.004 and 0.002 resolve it over 0.1 s; fine error must be below 2e-7 and improve by more than eight. The discontinuous drop uses c=2, initial height 0.1 m and zero speed, two step sizes (0.002/0.001 s) over 0.32 s, a 0.005 J impact energy budget above initial 0.980665 J, and 0.005 absolute position/velocity refinement tolerance. These synthetic budgets do not certify arbitrary aircraft parameters, native parity or general contact stability. Static and translating support checks are separate from impact behavior.

The user runs verification. Targeted delivery: 24 methods, estimated seconds to a few minutes on CPU, around 1 GB process RAM depending on Torch. The drop accounts for 480 substeps; the remaining scenarios use small batches and short trajectories. No network, native build or training is invoked. From the repository root:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --module terrain contact contact_simulation --output-dir outputs/backend-tests/contact-cpu
```

Artifacts: outputs/backend-tests/contact-cpu/tests.log and summary.json, including environment, source hashes, per-test status, time and resources. The explicit output directory retains earlier targeted reports. CHG-026 originally expected 214 full-discovery methods (190 previous +24 contact); CHG-035 adds 31 fuel methods for **245 current methods**, with fresh full-regression output directories in [contract 21](21-fuel-and-variable-mass.md), TST-227/335–338. A full regression command remains:

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/verify_generic.py --output-dir outputs/backend-tests/contact-regression-cpu
```

Select CUDA only explicitly with --device cuda:0; no fallback. Neither command was executed by the assistant. Actual execution status and evidence are tracked in [implementation-status.md](implementation-status.md) and [test.md](test.md); historical passes identify their recorded source snapshots. Traceability for result archival: CHG-027, TST-225/329–332.

## Reuse, references and limits

Static reference reads use src/models/FGLGear.cpp GetBodyForces, ComputeVerticalStrutForce and ComputeJacobian. The local checkout HEAD is `7a99f438711842fc86231ab6e3be37e184359b73`; its FGLGear.cpp is unmodified and has the same Git blob `8b509db923afe030301cd0c1a14ae6d1a5ffb39e` as the declared JSBSim v1.3.3 baseline commit `66f7fafc07fe13e7ede9db20873030fed2881713`. The checkout was not switched. The unilateral spring/damper responsibility and terrain-relative kinematics inform this design. JSBSim also has wheel axes, separate rebound/square damping, brake/rolling/static friction, cached multipliers and a projected Gauss–Seidel constraint workflow. Those are not reproduced or claimed equivalent here.

Local mjlab references: ../mjlab/src/mjlab/sensor/contact_sensor.py and terrains/primitive_terrains.py. They provide batched contact readout and plane/terrain responsibilities, while delegating contact dynamics to MuJoCo/mujoco_warp. Those engines' contact solvers are not reusable for independent pure-Torch aircraft states without adding another simulator. Keep the same separation between geometry, physical loads and upper-layer sensing/task logic. Native JSBSim similarly does not provide the batched Torch force kernel required here.

Reuse existing quaternion rotation, tensor ownership/checks, CG wrench aggregation, named continuous components, configuration hashing and Simulation fault/reset/snapshot handling. New code is limited to batched plane queries and the explicit point-contact law; it uses public Torch operations and dataclasses, with no new dependency or version restriction.

Wheel spin/steering/braking, static friction constraints, collision detection between bodies, meshes/heightfields, rotating ground, retractable/axis-dependent gear, impact impulses and complete native XML/contact equivalence remain later work. Fuel/moving CG, global Earth, advanced turbulence and training integration remain separate increments.
