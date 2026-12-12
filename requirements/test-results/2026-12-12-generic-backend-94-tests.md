# 通用组件与后端回归：94 项用户测试结果

- 记录日期：2026-12-12（Asia/Shanghai）；实际执行时间戳未提供。
- 证据：[用户提供的完整终端输出](2026-12-12-generic-backend-94-tests.txt)，从附件原样复制，助手未重跑或重建输出。
- 原附件：`9bbf8753-55d8-4010-a85f-9e88ba5b2887/Pasted text.txt`。
- 输出 SHA-256：`0f3af6c0d298ced8787ef7d63df889c79ba252e1246f9c42d559f11987a2bc13`。
- 关联：CHG-019/020、TST-301～309/311/314～317、BKE-013～018 及对应 NUM/FDM/SIM 支持子集；SCP-006/010/011、VAL-001/003/009/011。
- 结果：**14 个模块文件，94 项全部通过，用时 5.305 s，汇总 OK**；逐项均为 ok，没有失败、错误或跳过。

## 用户执行命令和汇总

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

```text
Ran 94 tests in 5.305s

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
| TST-315 | test_composition.py | 13 |
| TST-316 | test_actuator_bank.py | 7 |
| TST-317 | test_effectors.py | 10 |
| 合计 | 14 个模块文件 | 94 |

本轮覆盖新增 30 项命名组件、执行机构组、任意作用点与推力阵列测试，并回归原有 64 项。覆盖 Simulation 新阶段参数入口与旧三参数回调、当前质量/CG 更新及快照恢复、解析连续耦合、行故障/局部重置等已声明子集；不扩大为完整原生 JSBSim 兼容或各类飞机可训练。

## 环境及未覆盖项

- 用户提供了共享 workspace 命令，未提供实际设备、环境变量或 Python/Torch/驱动版本。脚本默认 CPU，但环境变量可覆盖；不标记 CUDA 或跨设备通过。
- 未提供被测源码摘要/commit。输出在 CHG-019 交付后回传，名称和数量与本轮脚本一致；不将分支 HEAD 当作未提交实现的完整版本凭据。
- TST-312 原生构建/导出、TST-313 原生数值比较、TST-109 隔离环境及 TST-310 基准未包含在 discover 中，继续待执行证据。
- TST-221 人工审阅、文档最小示例、完整机型、全球传播、任务和训练闭环不由这些单元测试自动验收。
- 5.305 s 仅为套件耗时，不作吞吐、加速比或与历史套件性能比较。

助手本轮仅归档结果和同步文档，没有修改代码、测试、依赖或容差，没有重跑任何项目逻辑。
