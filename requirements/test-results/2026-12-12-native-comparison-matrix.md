# Native comparison matrix: all four cells passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-034. The user reported both float32 commands passing. The assistant inspected and archived the generated reports without running verification. Together with CHG-032/033 float64 evidence, **TST-334 is Passed: 4/4 device/precision cells, 12/12 metrics per cell**. Each report has passed=true, zero failed/nonfinite elements and no error.

## Complete matrix and artifacts

| Device / precision | Result | Archived evidence |
| --- | --- | --- |
| CPU float64 | 12/12 Passed, CHG-032 | [Report](2026-12-12-native-comparison-cpu-f64.json), [interpretation](2026-12-12-native-comparison-cpu-f64.md) |
| CUDA float64, RTX 3060 | 12/12 Passed, CHG-033 | [Report](2026-12-12-native-comparison-cuda-f64.json), [interpretation](2026-12-12-native-comparison-cuda-f64.md) |
| CPU float32 | 12/12 Passed, CHG-034 | [Verbatim report](2026-12-12-native-comparison-cpu-f32.json) |
| CUDA float32, RTX 3060 | 12/12 Passed, CHG-034 | [Verbatim report](2026-12-12-native-comparison-cuda-f32.json) |

The newly archived reports are copied from outputs/native-reference/comparison-cpu-f32.json and comparison-cuda-0-f32.json. SHA-256 respectively:

- CPU float32: `8d31dda3f8d579a194e4f9290868081c1be44c0b99535fc50fb355841776ca6c`.
- CUDA float32: `8249614850fd451a94922c1834f8401adc60989d0bac7d7dc94bffb5728c9a29`.

All four reports identify the same native reference digest `096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d`, matching the generated/archived v1.3.3 data, and backend-source digest `7a87d61167480071b7bc2d3a4bf0ef067934c7c9c61e567e0f983d84bb10c9b5`. Native baseline: `66f7fafc07fe13e7ede9db20873030fed2881713`. Native generator provenance is retained in each report. Earlier generation/failure/float64 evidence is preserved unchanged.

New report environment: Python 3.10.12, Torch 2.14.1+cu130, Linux x86_64. CPU actual dtype torch.float32; CUDA actual device cuda:0, dtype torch.float32, hardware NVIDIA GeForce RTX 3060. Comparison timestamps: CPU 2026-12-12T08:51:17.094818+00:00 and CUDA 08:51:26.413541+00:00 (16:51 Asia/Shanghai). Duration and peak resources were not reported.

User commands:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float32 --output outputs/native-reference/comparison-cpu-f32.json
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float32 --output outputs/native-reference/comparison-cuda-0-f32.json
```

## Float32 errors and acceptance

| Metric | CPU maximum absolute error | CUDA maximum absolute error |
| --- | --- | --- |
| rotation.angle_rad | 1.472766513188617e-07 rad | 1.252792003469949e-07 rad |
| rotation.body_to_ned | 1.1920928955078125e-07 | 2.1131538119334436e-07 |
| rotation.quaternion_dot | 1.7578713595867157e-08 | 1.7578713595867157e-08 |
| table1d | 0 | 0 |
| table2d | 0 | 0 |
| function.reference/function | 4.76837158203125e-07 | 4.76837158203125e-07 |
| atmosphere.temperature_K | 3.0517578125e-05 K | 3.0517578125e-05 K |
| atmosphere.pressure_Pa | 0.0234375 Pa | 0.0234375 Pa |
| atmosphere.density_kg_m3 | 2.384185791015625e-07 kg/m3 | 2.384185791015625e-07 kg/m3 |
| atmosphere.sound_speed_m_s | 3.0517578125e-05 m/s | 3.0517578125e-05 m/s |
| accelerations.velocity_dot_m_s2 | 9.5367431640625e-07 m/s2 | 9.5367431640625e-07 m/s2 |
| accelerations.omega_dot_rad_s2 | 5.960464477539063e-08 rad/s2 | 5.960464477539063e-08 rad/s2 |

Use each metric's existing combined absolute-plus-relative criterion, not a global maximum across incompatible units. Float32 general tolerances remain atol=rtol=3e-6, rotation angle rtol=0, and atmosphere atol=3e-5/rtol=2e-5. No tolerance was changed for these runs. All individual elements met their own thresholds.

## Stage boundary

The planned CUDA/native stage is complete for its declared scope: full CPU and RTX-3060 CUDA unit/module regression each Passed 214 methods, fixed native generation Passed, and all four native comparison cells Passed. Native agreement covers the exported rotations, 1D/2D tables, function, dry standard atmosphere and instantaneous zero-planet-rate/no-contact rigid-body derivatives. It does not accept native parity for every generic module, complete JSBSim, other GPUs, aircraft trajectories, training or performance.

Isolated installation TST-109, performance TST-310, manual reviews and later generic features remain separate. No code, dependency, tolerance or test-count change was made during archival. The assistant only inspected/copied existing data and updated English records; no tests, imports, compilation, simulation, native execution or comparison were run.

Traceability: BKE-002/005/015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-001/002/003/009/011; TST-003/004/226/312/313/333/334. Live implementation status is in [the ledger](../implementation-status.md).
