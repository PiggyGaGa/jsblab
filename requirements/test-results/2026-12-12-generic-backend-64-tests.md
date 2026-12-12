# 通用后端与参考校验器：64 项用户测试结果

- 记录日期：2026-12-12（Asia/Shanghai）；用户没有提供实际执行时间戳。
- 证据：[用户提供的完整终端输出](2026-12-12-generic-backend-64-tests.txt)，由附件原样复制，未重新执行或重建测试输出。
- 原附件：`7010c625-692f-42c6-a3e9-9d74918b9329/Pasted text.txt`。
- 输出 SHA-256：`741f663e8612448953728811651d8dc164a8699186051a24fd5aa29ab816d5b6`。
- 关联：CHG-017/018、TST-301～309/311/314，以及对应 NUM/FDM/SIM/BKE 支持子集；SCP-006/010/011 要求据实追踪。
- 结果：**64 项全部通过，用时 3.408 s，汇总 OK**；逐项均为 ok，没有失败、错误或跳过。

## 用户执行命令和汇总

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

```text
Ran 64 tests in 3.408s

OK
```

## 模块范围

| 用例 | 脚本 | 通过数量 |
| --- | --- | --- |
| TST-301 | test_units.py | 3 |
| TST-302 | test_rotations.py | 4 |
| TST-303 | test_tables.py | 5 |
| TST-304 | test_mass.py | 6 |
| TST-305 | test_atmosphere.py | 4 |
| TST-306 | test_expressions.py | 6 |
| TST-307 | test_controls.py | 4 |
| TST-308 | test_aerodynamics_propeller.py | 5 |
| TST-309 | test_simulation.py | 14 |
| TST-311 | test_atmosphere_profiles.py | 4 |
| TST-314 | test_reference_validation.py | 9 |
| 合计 | 11 个模块文件 | 64 |

本轮覆盖 CHG-017 新增的 13 项配置/格式/比较错误处理测试，以及原有 51 项回归，包含共享大气初始化影响的 TST-305/309。参考校验器的合成样例仅用于测试格式和错误处理，不是原生 JSBSim 产生的数值证据。

## 环境及未覆盖项

- 用户命令为共享 workspace 的 unittest discover，不是隔离环境验证。没有提供 Python/Torch/驱动版本或实际设备；默认支持 CPU，但 JSBSIM_TORCH_TEST_DEVICE 可由父进程覆盖，因此不将此结果标为 CUDA 或跨设备通过。
- 没有提供被测源码摘要/commit。该输出在 CHG-017 交付后回传，与当前 64 项脚本名称及数量一致；不把分支 HEAD 当成未提交实现的完整版本凭据。
- TST-312 原生 C++ 构建/导出和 TST-313 原生数值比较均不在 discover 中，本结果不证明它们成功。
- TST-109 隔离环境、TST-310 性能基准、完整机型/全球传播/训练闭环仍无本轮执行证据。
- 3.408 s 是 unittest 套件报告耗时，不作仿真吞吐、加速比或性能提升结论；不与旧 51 项的耗时直接比较。

本次助手仅归档用户输出和同步文档，没有修改被测代码、测试或依赖，没有重跑测试、构建、参考导出或比较。
