# Native reference export: exporter compilation failed

Recorded on 2026-12-12 (Asia/Shanghai), CHG-030. The user ran TST-312 and supplied its failure output. The assistant read and archived the existing complete build log, inspected the archived source and corrected the exporter without executing a build or comparison.

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/export_reference.py --source thirdparty/jsbsim --jobs 2 --output outputs/native-reference/jsbsim-1.3.3.json
```

Result: **Failed at exporter compilation**, cmake --build exited with status 2. CMake configuration and native libJSBSim compilation/static linking completed. The exporter object failed at two uses of the protected constant `JSBSim::FGJSBBase::fttom`. No reference executable/export, final JSON or numerical comparison was produced by this attempt.

## Evidence and source snapshot

- Original log: outputs/native-reference/builds/native-reference-meb118n0/build.log.
- [Verbatim archived log](2026-12-12-native-export-build-failed.log), SHA-256 `208d6a761f95f5d2c6daf2338485b3c530ba69f07db07c25f2d5ae47661fb556`.
- Source baseline: v1.3.3 commit `66f7fafc07fe13e7ede9db20873030fed2881713`, exported by git archive into the failed build's source directory.
- Failed copied exporter/export.cpp SHA-256: `17ddae656b3b1bb1ffb89a7a0072312bb1bf9aaca5878293e0befec93089dcbf`.
- Failed copied exporter/CMakeLists.txt SHA-256: `f21bf24df5bcc71a1e2019ec0584fa0b0d59e976ed6386a6d49c5926c4135ab1`.
- Combined exporter SHA-256 from the logged configure command: `f79784aaa5f3546e84a17c69ac5dcdf30c928651cda07cd379387025a82e2558`.
- Recorded compiler: GNU C/C++ 11.4.0, /usr/bin/cc and /usr/bin/c++; Release build, two parallel jobs. Exact elapsed time, peak RAM and CMake version were not supplied and are not inferred.

The archived FGJSBBase.h declares protected at line 264 and fttom=0.3048 at line 270. The two compiler errors are in the failed exporter snapshot at lines 164 and 194 (geometric-height and gravity conversion). This is an exporter API-access defect, not evidence of a faulty native library, GPU problem or Torch numerical mismatch. The failed work directory is preserved unchanged.

## Correction and targeted rerun

CHG-030 introduces a local constexpr kFeetToMeters=0.3048 and uses it for both conversions. This is the exact international-foot factor already used in backend math/units.py and in the archived baseline. Public native physics calls, inputs, tolerances, baseline, dependencies and third-party sources are unchanged. No inheritance/access-control workaround is added. The normal generator automatically hashes the corrected copied exporter.

**Correction status: Pending user execution.** Rerun the original command above. It deliberately creates a fresh source/helper/build directory and new provenance; it does not reuse or edit the failed copied helper or cached library. Expected resources remain minutes to tens of minutes, two CPU jobs, around 1–3 GB RAM and hundreds of MB to roughly 1 GB per build; no GPU/network is needed. The previous failed artifacts remain on disk.

Output: outputs/native-reference/jsbsim-1.3.3.json and the newly printed build directory/build.log. Generation must exit zero before invoking the separate CPU float64 comparator from [workflow 20](../20-cuda-native-verification.md). Native numerical comparisons remain pending because no reference data was generated. CUDA status is not inferred from this CPU compilation failure. The earlier 214-method CPU backend evidence remains historical and its tested backend code is unchanged by this exporter-only fix.

Traceability: BKE-015, NUM-001, SCP-002/006/008–011/017/020, VAL-002/009; TST-003/004/226/312/313/334. TST-312 retains this Failed attempt and separately tracks the correction as Pending user execution. No additional unittest method or assistant verification run was added.
