# Local reference checkouts

These checkouts provide source for design, porting, and offline comparisons.
The uv workspace declares its runtime dependencies in the two member packages.

| Checkout | Origin | Reference |
| --- | --- | --- |
| `jsbsim/` | [JSBSim-Team/jsbsim](https://github.com/JSBSim-Team/jsbsim) | Baseline tag `v1.3.3`. The checkout inspected for CHG-011 sat at `7a99f438711842fc86231ab6e3be37e184359b73` with CMake version `1.3.4.dev1`. |
| `jsbgym/` | [sryu1/jsbgym](https://github.com/sryu1/jsbgym) | CHG-011 inspected commit `80adc75514ac2cf2d7120cc436a1cbfa49ba0bc8`, version `0.4.3`, for the first reference tasks. |
| `mjlab/` | [mujocolab/mjlab](https://github.com/mujocolab/mjlab) | CHG-038 copied the initial jsblab modules from the clean checkout at `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. |

The parent Git repository ignores the local checkouts. Reference files can be read
at a fixed revision with `git -C thirdparty/jsbsim show v1.3.3:<path>`. The mjlab
port records each copied source blob and the Apache 2.0 license in the
[jsblab environment contract](../requirements/22-jsblab-environment.md).

See the [JSBSim baseline](../requirements/11-jsbsim-baseline.md) and the
[reference task contract](../requirements/12-first-aircraft-and-tasks.md).
Traceability includes CHG-011 and CHG-038, SCP-006/008/012/020, BKE-012, and
TST-205/214/215/228.
