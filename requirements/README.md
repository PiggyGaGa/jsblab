# 需求目录

状态：**草案，待用户评审**。编写日期：2026-12-11。

本目录将“以 PyTorch 重实现 JSBSim，构建可并行训练的无人机环境，并接入 rsl-rl”的目标拆分为可追踪需求。当前明确暂不适配 Gymnasium。本轮仅建立文档；文档中的“应”描述预期能力，不表示已实现或已经批准实现。

## 阅读顺序

| 文档 | 内容 |
| --- | --- |
| [00-scope.md](00-scope.md) | 目标、范围、产品边界与总体约束 |
| [01-math-and-numerics.md](01-math-and-numerics.md) | L0：数学、坐标与数值基础 |
| [02-flight-dynamics-and-models.md](02-flight-dynamics-and-models.md) | L1：动力学模块及 JSBSim 兼容清单 |
| [03-batched-simulation.md](03-batched-simulation.md) | L2：批量运行时与性能约束 |
| [04-environments-and-tasks.md](04-environments-and-tasks.md) | L3：环境、任务和数据契约 |
| [05-rl-training.md](05-rl-training.md) | L4：算法适配与训练工作流 |
| [06-uav-applications.md](06-uav-applications.md) | L5：无人机应用与机型扩展 |
| [07-validation-and-milestones.md](07-validation-and-milestones.md) | 跨层验收矩阵和实施阶段门槛 |
| [08-open-decisions.md](08-open-decisions.md) | 尚未确认的技术选择及已确认范围决策 |
| [09-software-architecture.md](09-software-architecture.md) | 参考本地 mjlab 的软件框架、数据归属、生命周期与复用方案（待审阅） |
| [10-jsbsim-torch.md](10-jsbsim-torch.md) | 已确认的后端边界与训练优先原则，具体功能盘点及交付顺序（细节待审阅） |
| [11-jsbsim-baseline.md](11-jsbsim-baseline.md) | JSBSim 最新正式版移植基线、后端版本对齐与升级规则 |
| [12-first-aircraft-and-tasks.md](12-first-aircraft-and-tasks.md) | 按本地 JSBGym 确定的 C172、两项控制任务、11 维观测、奖励与迁移差异 |
| [test.md](test.md) | 需求—测试映射、执行约定和真实状态 |
| [changes.md](changes.md) | 每次变更的需求、测试和证据关联 |
| [../docs/README.md](../docs/README.md) | 已建立的目录骨架及各类文件放置规则（非功能实现） |
| [../docs/environment.md](../docs/environment.md) | uv workspace、依赖、解释器、锁文件与运行约定 |

## 需求约定

- 编号格式：`SCP-xxx`、`NUM-xxx`、`FDM-xxx`、`SIM-xxx`、`ENV-xxx`、`RL-xxx`、`APP-xxx`、`VAL-xxx`；后端专项使用 `BKE-xxx`，架构条目使用 `ARC-xxx`，审阅/测试用例使用 `TST-xxx`。编号在后续修订中保持稳定。
- **P0**：首个可信训练闭环必需；**P1**：首个闭环后优先扩展；**P2**：长期扩展或研究能力。优先级为建议，不代表删除长期目标。
- 每层表格给出需求、优先级和验收依据；文末说明依赖及待决事项。
- 验收要求中的量化数值若尚未确定，标记为 `TBD`，并关联决策编号。未冻结的门槛不能算作已经通过验收。
- “对照兼容”指明确模型、版本、工作包线和误差范围内的一致性；“扩展模型”需有独立依据，不宣称与 JSBSim 等价。
- 外部项目文档只作为技术依据，不能替代本仓库需求。优先稳定公共接口和兼容版本范围；实验记录实际使用的版本/提交，不默认限制安装版本。

## 评审与执行规则

当前已确定的是用户提出的总体目标、“先确定需求、再执行代码”的顺序、SCP-008～012 五条协作约束，以及 SCP-013 当前适配 rsl-rl、暂不适配 Gymnasium 的范围约束。其余首版范围、实现方案和性能目标仍是提案。协作规则见仓库根目录 [AGENTS.md](../AGENTS.md)。

新增已确认项：SCP-014/015 与 DEC-015/016，初期同仓维护独立后端 jsbsim_torch 与训练环境 jsblab，后端优先并行训练必需功能。首批机型/任务已按 DEC-019 和本地 JSBGym 落实；积分方案、具体接口及数值/性能门槛仍待确定。

环境管理已确认使用 uv（SCP-016 / DEC-017），依赖与本地成员已同步；尚未实现动力学功能，测试仍交由用户运行。

最新落实状态：成员构建/可编辑安装已启用（CHG-009），后端基线与版本对齐为 JSBSim 1.3.3（SCP-017 / DEC-018 / CHG-010）。没有动力学实现或兼容性通过证据，测试继续交由用户运行。

后续评审应依次完成：确认目标与首批机型 → 确认兼容范围与精度口径 → 确认环境及训练契约 → 冻结验收门槛 → 获得用户执行指令。当前文档不授权开始实现代码。

每次变更均在 [changes.md](changes.md) 关联需求编号和 [test.md](test.md) 用例编号，记录计划、待用户运行、通过或失败。测试前通知用户并提供脚本/命令，由用户运行；未经另行明确授权助手不得代跑。文档变更关联人工审阅项，无须新增测试脚本。新增或变更需求还应同步更新层间依赖、验收和决策记录。
