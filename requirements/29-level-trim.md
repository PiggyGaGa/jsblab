# Batched straight and level trim

Traceability covers FDM-007, BKE-008/026, SCP-014/022/023, ENV-016,
TRM-001–003, TST-402/403 and CHG-090.

| ID | Requirement | Acceptance |
| --- | --- | --- |
| TRM-001 | Solve longitudinal or full steady level flight for independent still-air batch rows. Use the model's own forces, mass, gravity and sampled memory. Bound each unknown and expose physical residuals and per-row convergence. | TST-402 |
| TRM-002 | Initialize a running fixed-pitch piston aircraft from its XML, including signed rotor speeds, held fuel flow, delivery and aerodynamic memory. Require all requested rows to converge before publishing reset defaults. | TST-403 |
| TRM-003 | Select trim through the aircraft configuration. Restore state and controls together on selected resets. Retain the existing task registry, play and train commands, and record the operating point. | TST-403 |

## Solver contract

`jsbsim_torch.models.solve_level_trim(runtime, controls, config)` reads the
constructor state and a control tensor shaped `[N, runtime.controls.size]`.
Each row specifies position in local NED metres, true airspeed through the
norm of body velocity, and yaw through the initial quaternion. Set a positive
speed and choose an airborne point within the aircraft's flight envelope.
Altitude, speed and yaw stay fixed during the search. Sideslip and body rates
are zero. Bank is zero in longitudinal mode. The solver uses heading as its
constraint, so ground track can differ slightly with nonzero bank and angle
of attack.

| Mode | Search variables | Residuals |
| --- | --- | --- |
| `longitudinal` | Angle of attack, pitch attitude, common throttle, pitch trim | CG down speed, body u and w accelerations, pitch acceleration |
| `full` | Longitudinal variables plus bank, roll trim and yaw trim | Longitudinal residuals plus body v acceleration and roll and yaw accelerations |
| Both with dynamic shafts | One signed angular speed per shaft | Each absolute shaft acceleration |

The rotor speed bounds for the direct solver are ordered pairs in
`shaft_limits_rad_s`, one per column of the `shaft` state. Omit them for a
model without a shaft. A single throttle drives all engine channels.
`LevelTrimConfig` selects normalized controls by name. The default names
are `throttle`, `fcs/pitch-trim-cmd-norm`, `fcs/roll-trim-cmd-norm` and
`fcs/yaw-trim-cmd-norm`. Throttle spans [0, 1] and trim channels span
[-1, 1]. Other inputs remain fixed. The default bank limit is 0.35 rad.

The solver compares each absolute residual against its own tolerance.
Defaults are 0.001 m/s for CG down speed, 0.001 m/s² for linear acceleration,
0.0001 rad/s² for angular acceleration and 0.01 rad/s² for shaft acceleration.
The search uses bounded finite differences and batched damped least squares
with `torch.linalg.lstsq`. Rows accept improvements independently. The
default limit is 30 iterations. `TrimResult` holds the candidate state,
controls, convergence mask, iteration counts and named residuals. Inspect
`converged` before consuming individual rows or call `require_convergence()`
to reject a failed batch. A failed solve may reflect the initial guess,
bounds or iteration budget.

The equilibrium applies at the specified fuel load. Fuel consumption continues
during flight. The criterion covers the listed variables and assumes other
dynamic subsystems already have suitable initial memory. Wind, gusts, steady
turns, climb and ground contact are outside this level-flight profile.

## Aircraft and task integration

For a compatible aircraft set `PistonAircraftCfg.trim` to
`LevelTrimConfig(mode="full")` or `LevelTrimConfig(mode="longitudinal")`.
Supply the desired speed through `velocity_body`, a running `initial_rpm`
guess, a fixed mixture in (0, 1], and the airframe's surface locks.
The backend builder accepts the same options through `trim` and
`trim_controls`. It intersects the angle-of-attack search interval with
the XML limits and uses engine idle and rated speeds with the propeller
spin direction. Aerodynamics, propeller loads and fuel routing use the same
prepared tick-zero state as the first RK4 stage.

The C172P example registers `Jsblab-Heading-Trim-C172P` under
`basic_control/config/c172p`. It requests 5,000 ft, 50 m/s and 270° yaw,
with flaps locked at zero and mixture held at 0.8. Initial guesses are
2,400 RPM and 0.8 throttle. The XML flight controls add trim to the policy's
aileron, elevator and rudder inputs before clipping. Zero policy actions
therefore retain the solved balance. The solver runs once at construction.
Ordinary indexed resets restore the prepared memory and command defaults.
An explicit reset state still takes precedence. Heading randomization
preserves the initial roll and pitch.

Training stores the `trim` summary in `run.json`. Both headless and Viser
playback include it in the session or evaluation JSON. The summary records
model identity, effective configuration, batch residual maxima, maximum
iterations used and the first row's state and named controls. The complete
batch is available as `env.runtime.trim_result`.

An initialized `ConfiguredSimulation` uses the solved controls when calling
`step()` without arguments. Explicit controls supply the entire command.
Trimmed backend snapshots use `configured-simulation/trim-v1` and carry
the solved controls. The loader checks both the reset state and controls
against the receiving operating point before modifying the simulation.
Untrimmed snapshots use the existing `configured-simulation/v1` format.

## Reference and adaptation

JSBSim v1.3.3 `thirdparty/jsbsim/src/initialization/FGTrim.cpp`,
`FGTrim::SetMode`, defines the longitudinal and full acceleration axes.
The native solver targets its own engine steady state and flight dynamics.
The Torch backend has explicit signed shaft dynamics, co-moving fuel CG,
held delivery and sampled aerodynamic history. It needs residuals evaluated
on that state for every batch row. `Simulation.initial_rates` shares
the step preparation and model evaluator with RK4, using zero ticks without
advancing the live simulation. Pitch and angle of attack are independent
variables so the moving CG down rate can be constrained directly. Dedicated
roll and yaw trim inputs keep the policy surface channels available.
Native JSBSim remains the offline comparison reference. Native numerical
equivalence requires separate validation.

The adjacent `../mjlab/src/mjlab/entity/entity.py` uses an initial-state
keyframe, and `../mjlab/src/mjlab/tasks/velocity/config/go1/` registers
data-driven variants. The flight adaptation uses the existing constructor
state and entity control defaults as the equivalent reset state, with the
copied registry and manager lifecycle. The original Heading and Turn tasks
use their existing untrimmed starts.

## User-run checks

From the workspace root with the locked workspace installed, run the unified
CPU check. Budget about 1–5 minutes and up to 3 GiB RAM. Logs and the
source guard go to `outputs/piston-aircraft/cpu.*/`.

```bash
bash tests/integration/verify_piston_aircraft.sh
```

TST-402 covers a synthetic aircraft with independent command names, an
unattainable row alongside feasible rows, longitudinal-only balance and
invalid inputs. TST-403 covers two C172P conditions in float64, a 30-tick
open-loop drift check, float32 entity defaults and partial reset. The short
drift limits are 0.01 m altitude, 0.01 m/s per velocity component and
0.001 rad/s per body rate. Inspect the trim report with this optional
CPU rollout (roughly 10–60 seconds, up to 2 GiB RAM).

```bash
mkdir -p outputs
uv run --locked --package jsblab play Jsblab-Heading-Trim-C172P \
  --agent zero --device cpu --num-envs 2 --steps 5 \
  --output outputs/level-trim.json
```

Use the [Viser example](../docs/tasks/Jsblab-Heading-Trim-C172P.md#play)
for visual inspection. Allow a few minutes and up to 4 GiB RAM on CPU
after installing the viewer dependencies. The terminal prints the browser
URL and the session summary.
