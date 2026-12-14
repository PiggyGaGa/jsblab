# L3：批量环境与任务

依赖：L2；任务使用 L1 暴露的状态与诊断量，不修改底层物理规律。

首批任务具体约定以 [12-first-aircraft-and-tasks.md](12-first-aircraft-and-tasks.md) 的 ENV-013/014 为准：本地 JSBGym 11 维观测、三舵面动作、STANDARD 每步奖励、参考预算/终止语义。不得把通用的按 dt 积分、超时截断或额外观测默认应用到对照任务。

## Task-family organization

ENV-015–017 in [contract 28](28-task-organization.md) define the objective-based
basic_control/tracking/takeoff_landing/navigation/multi_agent layout, shared
mjlab-style task factory and per-aircraft configuration, and preserved C172P
contracts through relocation. The four future families are scaffolds only.
Traceability: SCP-022/023, TST-393/394, CHG-082; runtime regression is Pending
user execution and manual review is Planned.

## 需求

| 编号 | 优先级 | 需求 | 验收依据 |
| --- | --- | --- | --- |
| ENV-001 | P0 | 提供原生 PyTorch 批量交互契约，通过薄适配层对接 rsl-rl VecEnv。 | 张量设备、形状、观测组、奖励、done 与 extras 满足声明的 rsl-rl 兼容契约。 |
| ENV-002 | P0 | 明确动作的维度、顺序、单位、归一化、限幅和映射层级。 | 原始动作、处理后指令和实际执行量可对照；越界/非法输入行为确定。 |
| ENV-003 | P0 | 观测按命名组组合，声明坐标系、单位、尺度、历史长度和可用信息。 | 观测维度可校验；actor 与 critic 信息隔离，避免特权信息泄漏。 |
| ENV-004 | P0 | 奖励按命名项组合，区分按时间积分的项与一次性终止项。 | 分项日志之和等于总奖励；控制周期变化的缩放规则明确。 |
| ENV-005 | P0 | 分别输出任务终止 terminated 和时限截断 truncated。 | 成功、失控、触地、非法状态及时限场景分别验证。 |
| ENV-006 | P0 | 定义自动重置时序，保存结束前最终观测及结束原因，不能被新回合初值覆盖。 | 同一步部分结束的批次通过验证；rsl-rl 适配能按实际版本正确处理超时 bootstrap。 |
| ENV-007 | P0 | 支持按环境重置初态、指令、动作历史、传感器历史、奖励累计及回合长度。 | 无跨回合历史泄漏，其余环境不受影响。 |
| ENV-008 | P0 | 支持基础域随机化：初态、模型参数、风和观测噪声，配置物理有效范围及采样时机。 | 可复现采样，随机参数可记录，满足质量/惯量等物理约束。 |
| ENV-009 | P1 | 任务可组合指令采样、课程、扰动和事件，并明确执行时序。 | 替换任务项无需改动动力学；课程状态可保存和恢复。 |
| ENV-010 | P1 | 支持传感器噪声、偏置、采样率、延迟和丢失等观测模型。 | 时间戳、队列和重置行为正确；真实状态与测量值可区分。 |
| ENV-011 | P0 | 提供无渲染训练模式及轨迹/指标记录；回放不应成为热路径依赖。 | 训练可独立运行，记录可用于失败分析。 |
| ENV-012 | P1 | 提供可选的飞行轨迹、姿态和控制量回放。 | 回放标明时间、坐标与单位，可与原始记录一致对应。 |

## 建议的数据契约

| 数据 | 原生张量接口要求 |
| --- | --- |
| actions | `[N, A]`，在选定 device 上；每种任务固定动作含义。 |
| observations | 命名组，每组为 `[N, ...]`；至少区分策略输入与可选价值网络特权输入。 |
| rewards | `[N]`，含分项诊断。 |
| terminated / truncated | 各为 `[N]` 布尔张量；同时触发时的优先级需明确定义。 |
| info / extras | 批量诊断、回合统计、结束原因和最终观测；设备及生命周期明确。 |
| reset | 接受种子、可选环境子集和初始条件，返回重置后的观测及信息。 |

这是内部契约提案，通过 rsl-rl 薄适配层转换为其公共 VecEnv 契约；不声称兼容所有 rsl-rl 版本。原生训练路径保持设备张量，动作/观测元数据按实际需要声明。

建议原生训练环境使用结束当步重置，但需先保存转移末态；适配层将 terminated/truncated 映射为 rsl-rl 所需的 done、timeout 及最终观测信息。具体语义以声明的公共契约为准，见 DEC-006。

## 时序要求

每个控制步应明确：处理动作 → 推进物理子步 → 计算结束前状态/观测、奖励和结束标志 → 保存结束转移及统计 → 重置结束环境 → 返回约定的观测与最终状态信息。噪声、指令更新和课程事件插入哪个阶段需写入任务配置规范。

## 技术依据

接口设计参考 [rsl-rl VecEnv](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/env/vec_env.py) 及本地 [mjlab wrapper](../../mjlab/src/mjlab/rl/vecenv_wrapper.py)。终止、截断和自动重置属于环境自身必须定义的语义。
