# 通用后端模块测试：用户执行结果

- 记录日期：2026-12-12（Asia/Shanghai）；实际运行时间戳未随输出提供。
- 执行者与证据：用户在当前对话中粘贴的完整 unittest 终端输出；下文为归档摘要，不是助手重新运行的日志。
- 关联：CHG-015/016、TST-301～309、VAL-011，以及各模块已声明的 NUM/FDM/SIM/BKE 子集。
- 结果：**51 项测试全部通过，用时 5.637 s，汇总为 OK**。逐项输出均为 ok，无失败、错误或跳过项。

## 命令

按用户消息中的 Markdown 转义还原：

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

用户提供的终端汇总：

```text
Ran 51 tests in 5.637s

OK
```

## 模块结果

用户逐项输出的模块及数量与当前脚本中的测试方法一致；以下数量来自输出和静态阅读，没有执行测试发现或项目导入。

| 用例 | 脚本 | 通过项数 |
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
| 合计 | 9 个模块文件 | 51 |

## 环境与证据边界

- 命令选择共享 workspace 的 jsbsim-torch 成员，未使用独立隔离环境。
- 未提供 JSBSIM_TORCH_TEST_DEVICE 环境变量取值、实际 device、Python/Torch/驱动版本及硬件信息。support.py 在变量未设置时默认 CPU，但粘贴命令无法证明父进程没有设置该变量，因此记录为 **设备未确认**，不推断 CUDA 通过。
- 结果在 CHG-015 交付之后回传；没有提供被测源码摘要或 commit，不能将当前分支 HEAD 当作被测未提交代码的完整版本证据。
- 5.637 s 是整个 unittest 运行耗时，不是仿真吞吐或加速比；TST-310 性能基准、TST-109 隔离环境独立性未由本结果覆盖。
- 通过范围是脚本实际覆盖的通用解析/边界/耦合回归；原生 JSBSim 数值等价、全球传播、完整飞机、随机过程、训练闭环及跨设备验证仍按原计划验收。

助手仅归档结果和同步文档，没有重跑测试、导入、仿真或基准，也没有修改被测代码。
