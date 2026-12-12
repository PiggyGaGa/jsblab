# Native comparison: CPU float64 passed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-032. The user supplied the successful comparator output. The assistant read and archived the existing JSON report without running project logic.

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/comparison-cpu-f64.json
```

**Passed: all 12 metrics**, zero failed/nonfinite elements and empty failure-index lists. The final report has passed=true, actual device cpu and dtype torch.float64. Original tolerances are unchanged.

| Evidence | SHA-256 |
| --- | --- |
| [Verbatim comparison report](2026-12-12-native-comparison-cpu-f64.json), copied from outputs/native-reference/comparison-cpu-f64.json | 73633c0480912e71bfd70578ba6a8621a0d375ced7e4a124a0a226cf3279c000 |
| Reference data, identical to the [archived generated file](2026-12-12-native-reference-generated.json) | 096ff4f3ac3e696f945f12657cf044afdc69ca6d1837c614ea1cf7756898e10d |
| Comparator's recorded backend-source digest | 7a87d61167480071b7bc2d3a4bf0ef067934c7c9c61e567e0f983d84bb10c9b5 |

The reference digest in the report matches the current generated file and its archive. Baseline: JSBSim v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713`; generator provenance is retained in the report. Environment: Python 3.10.12, Torch 2.14.1+cu130, CPU x86_64/Linux. Comparison timestamp: 2026-12-12T08:45:11.761323+00:00 (16:45 Asia/Shanghai). CUDA runtime metadata does not indicate CUDA execution for this command. Duration and peak memory were not reported. The comparator backend digest uses a different file-set/hash layout from the unittest runner; these digests must not be compared as if their definitions were identical.

| Metric | Maximum absolute error | Result |
| --- | --- | --- |
| rotation.angle_rad | 2.930313799829486e-17 rad | Passed |
| rotation.body_to_ned | 4.440892098500626e-16 | Passed |
| rotation.quaternion_dot | 0 | Passed |
| table1d | 0 | Passed |
| table2d | 0 | Passed |
| function.reference/function | 0 | Passed |
| atmosphere.temperature_K | 5.684341886080802e-14 K | Passed |
| atmosphere.pressure_Pa | 1.4551915228366852e-11 Pa | Passed |
| atmosphere.density_kg_m3 | 4.440892098500626e-16 kg/m3 | Passed |
| atmosphere.sound_speed_m_s | 5.684341886080802e-14 m/s | Passed |
| accelerations.velocity_dot_m_s2 | 1.7763568394002505e-15 m/s2 | Passed |
| accelerations.omega_dot_rad_s2 | 1.6653345369377348e-16 rad/s2 | Passed |

This establishes CPU float64 agreement for the exported rotation, 1D/2D lookup, single function, dry standard atmosphere and instantaneous fixed-frame/no-contact acceleration cases. It does not establish native agreement for other modules, aircraft trajectories, complete JSBSim, training or performance. Strict reference parsing and numerical comparison succeeded in this cell; generation was accepted separately in CHG-031.

TST-313 CPU float64 Passed; TST-334 matrix is **1/4 complete**. CUDA float64 and both float32 cells remain Pending user execution. Next user command:

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cuda:0 --dtype float64 --output outputs/native-reference/comparison-cuda-0-f64.json
```

Estimated seconds to tens of seconds, around 1 GB host RAM and roughly 1–3 GB CUDA context/libraries plus small tensor allocations; no native rebuild/network. Require all 12 metrics passing with the same reference digest, explicit CUDA float64 and unchanged tolerances. See [workflow 20](../20-cuda-native-verification.md) for float32 follow-up and evidence handling.

Traceability: BKE-015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-002/009; TST-003/004/226/313/334. This archival update changes no code, dependencies, tolerances or test count; no assistant verification was executed.
