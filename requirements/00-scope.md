# 项目范围与总体需求

状态：待评审草案。

## 产品目标

建立可复用的无人机强化学习基础设施：用户选择或定义飞行器模型，组合任务配置，在 CPU 上调试、在 GPU 上进行大量并行仿真，结合 rsl-rl 训练并评估策略。最终形成类似 mjlab 的建模、环境、训练、回放和评估体验。

## 总体需求

| 编号 | 优先级 | 需求 | 验收依据 |
| --- | --- | --- | --- |
| SCP-001 | P0 | 飞行状态推进和训练采样热路径应基于 PyTorch 批量张量运算。 | 热路径剖析，确认没有逐环境 JSBSim 实例调用。 |
| SCP-002 | P0 | 应保留原生 JSBSim 作为离线数值对照，明确参考版本、配置和差异。 | 对照报告可由固定输入重建。 |
| SCP-003 | P0 | 动力学、运行时、任务及算法适配应分层解耦。 | 更换奖励或训练器不改变底层力与力矩模型。 |
| SCP-004 | P0 | Demonstrate an aircraft with one closed-loop task and an rsl-rl PPO training, evaluation, and inference workflow. | The C172P demonstration is Milestone 2 under DEC-028. Acceptance follows the applicable VAL-001–007 criteria. |
| SCP-005 | P1 | 应通过模型和任务扩展覆盖固定翼与多旋翼，并为 VTOL/复合构型保留扩展契约。 | 增加另一类机型时复用运行时和训练流程。 |
| SCP-006 | P0 | 所有对外能力应声明实现状态、适用包线和已知限制。 | README、兼容清单与验证证据一致。 |
| SCP-007 | P0 | 模型、配置、第三方代码及参考数据应记录来源和许可证。 | 所用资产可追溯，发布前完成许可证核查。 |
| SCP-008 | P0 | 优先复用标准库、现有依赖及成熟组件；仅在不能满足需求时实现必要部分，并记录理由。 | TST-001：变更记录给出复用评估、采用方案及自研必要性。 |
| SCP-009 | P0 | 保持依赖精简，优先稳定公共接口与必要的兼容版本范围，避免无依据的精确版本限制和多版本适配分支。 | TST-002：新增依赖和版本限制有必要性说明；实际实验版本单独记录。 |
| SCP-010 | P0 | 测试执行前先通知用户，提供脚本、命令、目的和资源说明，由用户运行；未经另行明确授权助手不得代跑。 | TST-003：执行主体、通知、结果来源和状态有记录，未运行不写通过。 |
| SCP-011 | P0 | 每次需求、文档、代码或配置变更均关联需求与测试用例，记录验证状态和证据。 | TST-004：requirements/changes.md 与 requirements/test.md 双向可追踪。 |
| SCP-012 | P0 | 不明确的设计可参考 mjlab，记录实际参考位置、复用方式及与飞行动力学需求的差异。 | TST-005：遇到不明确设计时记录参考或仍待确认的问题，不凭猜测实现。 |
| SCP-013 | P0 | 训练接口以适配 rsl-rl 为目标，原生 PyTorch 批量环境通过薄适配层对接其公共 VecEnv 契约。 | TST-206/218：范围、架构、依赖策略及验收计划一致指向 rsl-rl；运行期验证关联 TST-103/105。 |
| SCP-014 | P0 | 初期同仓维护独立的 jsbsim_torch 后端包和 jsblab 训练环境包；后端独立安装/运行，禁止反向依赖，接口稳定及独立验收后再评估拆仓。 | 架构审阅 TST-207；未来独立性验证 TST-109 / VAL-010。 |
| SCP-015 | P0 | jsbsim_torch 优先并行训练的通用能力，从首个实现起采用批量语义，不以完整 JSBSim 兼容为首版前置。 | 功能审阅 TST-208/219，数值/批量/性能关联 TST-101～104/301～310。 |
| SCP-016 | P0 | 统一采用 uv workspace 管理双包依赖、共享开发环境与锁文件，程序经 uv run 执行；不混用多套环境，锁文件与包兼容范围分别管理。 | 人工审阅 TST-210，未来环境同步及入口验证 TST-110；后端独立性另用 TST-109。 |
| SCP-017 | P0 | jsbsim-torch 版本与 JSBSim 移植基线一致，从最新正式发行版开始移植，记录 tag/完整提交及核查来源，功能覆盖另行声明与验收。 | BKE-011；人工审阅 TST-213，未来对照 TST-102。 |
| SCP-018 | P0 | 本仓库所有后续 Git commit 的标题和正文必须使用英语。 | TST-216 人工审阅提交信息，提交结果以 Git 历史为证据，不运行测试脚本。 |
| SCP-019 | P0 | 创建并使用 develop 开发分支，后续在 develop 或其派生功能分支开发，不直接在 main 开发；分支名称不使用 codex/ 前缀，编辑/提交前确认当前分支。 | TST-217 通过 Git 状态、分支指向及协作规则人工审阅；不运行测试脚本。 |
| SCP-020 | P0 | 先实现 jsbsim_torch 通用功能，暂不实现特定机型；面向最终覆盖各类飞机强化学习任务，不以单机型约束物理模块、接口或开发顺序。 | TST-219 人工审阅、TST-301～309 模块验证；后续跨构型验收单独补充。 |
| SCP-021 | P0 | Deliver the necessary generic `jsbsim_torch` and `jsblab` modules as Milestone 1. Use C172P to demonstrate training and inference as Milestone 2. | DEC-028 and TST-229 define and review the two milestone boundaries. [Milestone contract](23-generic-milestone.md). |
| SCP-022 | P0 | Use every aircraft example to drive and validate reusable software. Represent aircraft and task differences as model data, registration, and configuration over shared components. Add framework behavior for identifiable reusable capabilities. | TST-231 reviews module boundaries, data-driven selection, and the reusable requirement served by new behavior. |
| SCP-023 | P0 | Reuse mjlab's applicable functionality, configuration structure, interfaces and lifecycle. Matching names or writing reduced replacements is insufficient. Start from the user's copied source, retain licensed common behavior and adapt only requirement-backed JSBSim/backend connections. | TST-233 reviews the source-pair audit, copy provenance and minimal adaptation map in contracts 24/25. TST-359–363 verify the copied CLI, managers, backend bridge and workflows under CHG-060; all changed-source execution is pending. |

SCP-008～020 为用户已声明或认可的约束。用户已授权通用实现并回传 51 项模块通过输出（CHG-016），契约/边界见 [13-generic-backend.md](13-generic-backend.md)。状态见 [test.md](test.md)，约束审阅对应 VAL-009，隔离独立性对应 VAL-010，均不因模块通过而自动完成。

## 范围划分

当前先实施通用数学、六自由度、质量、大气、气动/推进/控制组件、表达式及批量运行时。机型接入、随机过程、任务和 PPO 集成按后续阶段推进，不以特定机型阻塞通用能力建设。

L0～L2 归属独立后端 jsbsim_torch，L3～L5 归属 jsblab。优先完成可验证的批量物理能力，再接入任务与训练；纯动力学不得依赖 RL 框架。具体盘点、复用策略及优先级见 [10-jsbsim-torch.md](10-jsbsim-torch.md)。

长期目标包括：更完整的 JSBSim 功能覆盖、多机型、地面反力、复杂推进、传感器误差、课程学习、航迹任务、多 GPU 和外部系统集成。具体优先级见各层文档。

以下能力不自动包含在首版：全部 JSBSim XML 无修改加载、完整 API/属性树兼容、全流程可微、视觉渲染、真实飞控部署、多机交互及实机迁移。它们需要单独的需求、模型依据和验收标准。

训练接入范围已确定为 rsl-rl；内部契约明确观测、动作、奖励、终止与截断的语义。

## 关键边界

1. 并行环境首先表示相互独立的飞行器实例；同一环境内多架无人机交互属于另外的扩展能力。
2. 多构型框架不意味着同一批次必须混合不同拓扑。首版建议同一批次具有相同模型结构，允许参数不同。
3. GPU 加速与动力学可信度均为验收维度，不能单凭训练奖励上升宣称物理正确。
4. 通用算法支持通过稳定环境接口实现；首版不要求重写 rsl-rl 或实现完整算法库。
5. PyTorch 是指定核心技术；当前局部 NED、wxyz、RK4 及显式子系统状态见第 13 号文档，其他传播器和编译优化按需求扩展。

## 外部依据

[JSBSim 参考手册](https://jsbsim-team.github.io/jsbsim-reference-manual/)用于识别飞行动力学领域范围；[mjlab](https://github.com/mujocolab/mjlab)用于参考可组合环境与 GPU 训练工作流。两者的功能集合不直接成为 jsblab 首版承诺。
