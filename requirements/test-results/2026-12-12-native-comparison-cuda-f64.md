# Native comparison: CUDA float64 passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-033. The user reported all metrics passing. The assistant inspected and archived the existing CUDA float64 JSON report without running verification.

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float64 --output outputs/native-reference/comparison-cuda-0-f64.json
```

**Passed: all 12 metrics**, zero failed/nonfinite elements, no error and passed=true. Original tolerances are unchanged. Actual device cuda:0, dtype torch.float64, hardware NVIDIA GeForce RTX 3060, Python 3.10.12, Torch 2.14.1+cu130, CUDA runtime metadata 13.0. Timestamp: 2026-12-12T08:47:40.774313+00:00 (16:47 Asia/Shanghai). Duration and peak resources were not reported.

| Evidence | SHA-256 |
| --- | --- |
| [Verbatim CUDA comparison report](2026-12-12-native-comparison-cuda-f64.json) | 42f043e3dafd63743599131a71deff96edff0d63686b2345c40be77af02ebe74 |
| Recorded reference digest, matching [archived native data](2026-12-12-native-reference-generated.json) and CPU float64 | 096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d |
| Recorded backend-source digest, matching CPU float64 | 7a87d61167480071b7bc2d3a4bf0ef067934c7c9c61e567e0f983d84bb10c9b5 |

Native baseline: JSBSim v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713`. Full native generator/source/executable provenance is retained in the report. Both float64 cells compare the same reference and backend source set, rather than using a Torch CPU result as native truth.

| Metric | Maximum absolute error |
| --- | --- |
| rotation.angle_rad | 2.474896928374148e-16 rad |
| rotation.body_to_ned | 4.440892098500626e-16 |
| rotation.quaternion_dot | 2.7755575615628914e-17 |
| table1d / table2d / function.reference/function | 0 for each |
| atmosphere.temperature_K | 5.684341886080802e-14 K |
| atmosphere.pressure_Pa | 1.4551915228366852e-11 Pa |
| atmosphere.density_kg_m3 | 4.440892098500626e-16 kg/m3 |
| atmosphere.sound_speed_m_s | 5.684341886080802e-14 m/s |
| accelerations.velocity_dot_m_s2 | 1.7763568394002505e-15 m/s2 |
| accelerations.omega_dot_rad_s2 | 1.6653345369377348e-16 rad/s2 |

TST-313 CPU and CUDA float64 cells Passed. TST-334 matrix is **2/4 complete**. At inspection, neither outputs/native-reference/comparison-cpu-f32.json nor comparison-cuda-0-f32.json existed, so no float32 result is inferred from the user's all-passed message, which follows the CUDA float64 command. Both float32 cells remain Pending user execution:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float32 --output outputs/native-reference/comparison-cpu-f32.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float32 --output outputs/native-reference/comparison-cuda-0-f32.json
```

Estimated seconds to tens of seconds each, around 1 GB host RAM; CUDA additionally uses roughly 1–3 GB context/libraries plus small tensors. No rebuild/network is needed. Require 12 metrics passing in each report with the same reference digest and original float32 tolerances. Artifacts are the named output JSON files. See [workflow 20](../20-cuda-native-verification.md).

Agreement covers only the exported rotation, 1D/2D tables, function, dry standard atmosphere and instantaneous fixed-frame/no-contact acceleration cases. It does not establish full JSBSim, other modules/hardware, aircraft trajectories, performance or training acceptance. No implementation, dependency, tolerance or test-count change was made during archival.

Traceability: BKE-015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-002/009; TST-003/004/226/313/334. Manual review remains separate.
