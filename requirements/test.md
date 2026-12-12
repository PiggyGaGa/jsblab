# 需求与测试计划

本文件是测试用例索引与状态记录。用户已回传 TST-301～309/311/314～317 共 94 项全部通过输出，用时 5.305 s，见 [本轮结果和原始输出](test-results/2026-12-12-generic-backend-94-tests.md)（CHG-020）；实际设备/版本未确认。旧 51/64 项证据仍保留。TST-310 基准及 TST-109 隔离验证仍待运行。命令见 [后端测试说明](../packages/jsbsim_torch/tests/README.md)。测试由用户执行，未经明确授权助手不得代跑。

CHG-017 新增显式大气 profile、离线原生数据及比较工具。本轮 64 项覆盖新增 13 项和共享初始化修改后的回归；TST-312 原生构建/导出、TST-313 数值对照尚无用户执行证据，不能由单元测试通过替代。

CHG-019 新增命名连续组件、执行机构组和力系组合。CHG-020 已记录 TST-315～317 共 30 项及原有 64 项回归全部通过，包含公共导出、controls 和 Simulation 回调分发修改后的验证。契约见 [第 15 号文档](15-generic-composition.md)。人工审阅、原生对照、设备覆盖和性能仍单独验收。

CHG-021 新增三维查表和函数 XML 切片导入，TST-318/319 共 22 项及共享导出/解析修改后的完整回归预计 116 项，均待用户运行。上述 94 项结果仅对应 CHG-020，不自动适用于本轮修改。契约见 [第 16 号文档](16-three-dimensional-tables.md)。

CHG-022 originally deferred new test work. CHG-023 responds to the user's request for scripts: TST-320–328 now have 74 methods across nine files, plus reporting tool TST-329. All are **Pending user execution**. Full discovery expects 190 methods including 116 existing regressions. No project logic was run by the assistant, and historical evidence is not extended. See [verification contract 18](18-generic-verification.md) and [implementation status](implementation-status.md).

## 执行与状态

- 每次变更引用需求编号、下表用例编号及变更记录编号；每项用例反向列出覆盖需求。
- 功能测试进入实现阶段后优先复用成熟测试工具，提供最小相关命令，不默认要求用户运行全部测试。
- 交付测试时说明用途、前置依赖、命令、预计 CPU/GPU/时间/内存资源、输出位置及通过标准；未知资源估计明确标为未知。
- 状态使用“计划（脚本未实现）”“待用户审阅”“待用户运行”“通过”“失败”。未运行不等于通过，用户提供的结果应记录日期、环境、结果摘要和证据位置。
- 下列治理项为人工审阅；无需编写或执行脚本。助手阅读文件不代表用户已确认通过。

## 协作约束审阅

| 用例编号 | 需求 | 人工审阅标准 | 当前状态 |
| --- | --- | --- | --- |
| TST-001 | SCP-008 | 新增实现说明成熟组件能否复用，以及必要自研部分的原因。 | CHG-015 已提供通用实现及复用说明，人工审阅仍待用户确认。 |
| TST-002 | SCP-009、RL-001、DEC-006 | 依赖策略采用公共接口与必要兼容范围；精确版本限制有证据，实验版本记录独立。 | 待用户审阅。 |
| TST-003 | SCP-010 | 有测试前通知和交付信息，执行主体符合用户要求，结果来源真实。 | 待用户审阅；本次未运行测试。 |
| TST-004 | SCP-011、VAL-009 | 每次变更具有需求与用例编号、执行状态和证据，文档变更也可追溯。 | 待用户审阅。 |
| TST-005 | SCP-012 | 不明确设计可追溯到实际参考的 mjlab 文件及取舍，未解决项仍保留待确认。 | 待用户审阅；CHG-003 已记录本地 mjlab 参考位置及架构取舍。 |

## 功能验证计划

| 用例编号 | 覆盖需求与验收 | 计划验证内容 | 当前状态 |
| --- | --- | --- | --- |
| TST-101 | NUM-001～010、FDM-001～002、VAL-001 | 单位、坐标、解析运动及数值收敛。 | 通用子集 TST-301～305/309 已由用户运行通过（CHG-016）；全球坐标等未覆盖部分仍计划，不将完整集合标记通过。 |
| TST-102 | FDM-003～009、SCP-002、VAL-002 | 通用模块及后续目标模型的原生数值对照。 | TST-312/313 已交付不加载机型的通用模块工具，待用户执行；完整模型对照尚未实施。 |
| TST-103 | SIM-001～008、ENV-001～008、RL-003～005、SCP-013、VAL-003 | 批次、重置、随机流、环境终止与 rsl-rl rollout 契约。 | TST-309 的通用确定性子集已由用户运行通过（CHG-016）；随机过程、环境及 RL 契约仍计划。 |
| TST-104 | SIM-009、SCP-001、VAL-004 | 仿真/采样/训练性能与显存。 | 通用无外力刚体 TST-310 已编写，待用户选择运行；机型/端到端训练及相对加速比未覆盖。 |
| TST-105 | RL-001～008、APP-001～002、SCP-013、VAL-005 | 原生批量环境经 rsl-rl 适配完成 PPO 训练闭环和任务指标验证。 | 计划（脚本未实现）。 |
| TST-106 | RL-007、RL-009、VAL-006 | 恢复等级和策略导出一致性。 | 计划（脚本未实现）。 |
| TST-107 | SCP-006～007、VAL-007 | 文档状态、模型来源及许可证人工审阅。 | 计划（待首版交付）。 |
| TST-108 | APP-003～007、FDM-010～013、VAL-008 | 后续机型与任务扩展、鲁棒性评估。 | 计划（脚本未实现）。 |
| TST-109 | SCP-014、BKE-001/003/008/010、ARC-009、VAL-010 | 最小隔离环境独立导入、加载通用函数模型、批量推进和局部重置；后续机型/离线初态另验收。 | 已提供隔离 uv 命令及模块脚本，待用户单独选择执行；共享 workspace 结果不证明独立性。 |
| TST-110 | SCP-016、ARC-012、DEC-017 | 确认根环境、成员选择、可编辑来源及包入口；用户运行 docs/environment.md 中的导入检查，两个 __file__ 指向本仓库对应 src。 | 待用户运行导入检查；用户已报告依赖同步，本轮 uv lock/sync 成功构建并安装两个成员，不代表完整用例已通过。 |
| TST-111 | APP-010、ENV-013/014、ENV-005～007、VAL-003/005 | 同一物理真值与动作下对照本地 JSBGym 的 11 维观测、航迹误差、STANDARD 奖励、299 次有效预算及 terminated 语义；再比较完整后端轨迹与批量重置。包括 ±180°、有风时 track/yaw 不同及初始观测不重复扣步等边界。 | 计划（脚本未实现），未来通知用户后交付运行。 |
| TST-112 | BKE-012、SCP-002/017、FDM-008～010、VAL-002 | 核查所用源码和 c172p/eng_io320/prop_75in2f 来自 v1.3.3，完整记录模型依赖、单位/算子、燃油质量及参考初始化；开发 HEAD 结果不得充当正式基线。 | 计划（脚本未实现），本轮只完成静态盘点。 |

功能验证进入具体实现时，将以上集合细化为可独立运行的用例和脚本位置；没有实际脚本时不得提供虚构运行命令。

## 架构人工审阅（CHG-003，按 CHG-004/005 修订）

以下用例仅供用户阅读 [架构草案](09-software-architecture.md) 时审阅，当前均未标记通过，不执行任何脚本。

| 用例编号 | 覆盖需求 | 人工审阅标准 | 当前状态 |
| --- | --- | --- | --- |
| TST-201 | ARC-001/003/005、SCP-003、ENV-009 | 模块职责、依赖方向、Scene/Entity 和配置/任务边界明确，首版范围可接受。 | 待用户审阅。 |
| TST-202 | ARC-002/003/008、FDM-008/009、SIM-001/004/005 | 模型/参数/状态/派生量/视图所有权明确，局部重置无重复状态来源。 | 待用户审阅。 |
| TST-203 | ARC-004/006、ENV-001/005～007、RL-004/005、SCP-013 | 物理子步、奖励/最终观测、指令、历史、自动重置和 rsl-rl 适配契约时序完整。 | 待用户审阅。 |
| TST-204 | ARC-005～008、SCP-008/009/013、RL-001 | 成熟能力复用及必要自研边界有理由，依赖分组简单，无默认精确版本绑定，训练依赖与 rsl-rl 适配目标一致。 | 待用户审阅。 |
| TST-205 | ARC-007、SCP-012 | 已列出实际读取的 mjlab 文件、参考背景、耦合证据、复用取舍及未决项。 | 待用户审阅。 |
| TST-206 | SCP-013、ENV-001、RL-001/011、ARC-006、DEC-014、VAL-009 | 人工审阅 README、需求、目录提案和验收计划，确认原生 PyTorch 批量环境、rsl-rl 薄适配层及其依赖和验收契约一致。 | 待用户审阅；范围决策已确认，文档一致性尚未由用户验收。 |
| TST-207 | SCP-014、ARC-009、BKE-001/010、DEC-015 | 人工审阅同仓双包、后端单向依赖、数据归属、资产引用及后续拆仓条件，确保旧单包结构已替换。 | 原则已确认，修订文档待用户审阅；未运行独立性测试。 |
| TST-208 | SCP-015、ARC-010、BKE-002～009、DEC-016 | 人工审阅训练优先功能清单、条件必需规则、复用方案与 requirement/test 映射；批量能力从首个实现开始。 | 原则已确认，具体功能清单待用户审阅；未运行功能测试。 |
| TST-209 | ARC-011、SCP-003/006/011/014/015、BKE-001/007 | 人工审阅 docs 目录树与实际 README 骨架：双包边界、物理资产/训练资产分离、源码/入口/工具/测试放置及编号映射清晰，未创建空实现或虚构可执行命令。 | 待用户审阅；未运行测试。 |
| TST-210 | SCP-009/016、ARC-012、DEC-017 | 人工审阅根/成员元数据、uv.lock、解释器及环境说明，确认虚拟根、统一环境、本地后端引用和兼容范围与锁文件区分。 | 待用户审阅；CHG-009 已启用成员打包并安装，未运行导入或功能测试。 |
| TST-211 | SCP-008/009/016、SIM-002、RL-001/003、ARC-012 | 人工审阅核心依赖归属、公共来源与必要下限，确认后端无训练框架依赖；导入检查仅验证包定位，Torch CPU/CUDA 及 rsl-rl 行为需单独验证。 | 待用户审阅；环境已同步，未运行功能测试。 |
| TST-212 | SCP-009/014/016、BKE-001、ARC-009/012 | 人工审阅成员 uv_build 声明、最小入口及锁文件 editable 来源，确认根仍虚拟，安装成功与功能通过分别记录。 | 待用户审阅；安装日志已记录于 CHG-009，导入检查待用户运行。 |
| TST-213 | SCP-017、BKE-011、DEC-018、SCP-002 | 人工审阅官方最新正式发布来源、基线 tag/完整提交、后端发行版本、锁文件和文档，确认版本对齐且功能覆盖单独声明；后续对照数据绑定该基线。 | 待用户审阅；已同步版本及可编辑安装，未运行导入或功能兼容性测试。 |
| TST-214 | APP-010、ENV-013/014、DEC-001/002/019/021 | 后续选择第 12 号案例时，审阅 C172/两项任务及 3 动作/11 观测等参考语义；不将案例参数当作通用后端约束。 | 来源已静态阅读，案例接入后置；无机型实现或运行结果。 |
| TST-215 | BKE-012、DEC-020、SCP-017 | 人工审阅第三方 origin/HEAD、正式 tag、模型文件/blob 与必要功能盘点，确认工作区保留原状、物理基线和任务参考分开记录。 | 静态记录已完成，待用户审阅；未执行基线或模型测试。 |
| TST-216 | SCP-018、SCP-011 | 人工审阅 commit 标题/正文为英语、提交范围与需求一致；Git 检查确认第三方克隆和本地环境未进入提交，提交后读取历史与工作区状态。 | 本次执行提交审阅，具体提交结果以 Git 历史为证据；不属于功能测试通过。 |
| TST-217 | SCP-019、SCP-011/018 | 人工读取 Git 状态和分支指向，确认已创建并切换 develop，规则变更在 develop 提交，main 保持原提交，且无 codex/ 前缀；后续编辑/提交前确认分支。 | develop 已从 66fffbd 创建并切换；提交结果以 Git 历史为证据，不代表功能测试通过。 |
| TST-218 | SCP-011/013、ENV-001、RL-001/011、ARC-006、DEC-014、VAL-009 | 人工审阅 CHG-014 文档差异：说明直接围绕原生 PyTorch 环境和 rsl-rl 组织，清除历史候选接口及其排除说明，保留需求编号、JSBGym 参考来源和终止/截断/自动重置语义。 | 文档已修订，待用户审阅；未运行测试或项目逻辑。 |
| TST-219 | SCP-020、BKE-013/014、DEC-021、VAL-009 | 审阅通用后端无特定机型参数/固定动作或观测维数，当前契约、支持限制和模块/用例一致；第 12 号文档为后续案例，不能据此宣称各类飞机已可训练。 | 文档及代码已编写，待用户审阅；未执行项目逻辑。 |
| TST-220 | SCP-002/006/010/011/017/020、BKE-015、VAL-002/009 | 审阅参考源码固定完整提交、原生公共模块调用、无机型/训练热路径依赖、出处与单位、默认 ISA 保留及工具/数值验收边界。 | 静态说明与代码已交付，待用户审阅；未构建或执行。 |
| TST-221 | SCP-008～011/020、BKE-013/014/016～018、DEC-023、VAL-009 | 审阅命名布局、同阶段只读组件、当前质量参数与快照身份、物理单位、连续执行机构近似、力系移矩及成熟功能复用；无机型或隐式历史。 | CHG-019 代码和第 15 号文档已编写，待用户审阅。 |
| TST-222 | SCP-008～011/017/020、NUM-010、BKE-006/014/019、DEC-024、VAL-009 | 审阅三维表独立切片网格/夹紧、固定参数所有权、查询梯度、填充开销、严格 XML 维数/属性限制、正式源码与复用依据。 | CHG-021 代码与第 16 号文档已编写，待用户审阅。 |
| TST-223 | SCP-008–012/017/020, BKE-020–026, DEC-025, VAL-009 | Review explicit random/sampled lifecycle, rotor inertia/reaction, strict model/parameter/initial-state interfaces, reuse, deferred tests and the separate status ledger. | Pending user review; implementation is unverified, new scripts deferred. |
| TST-224 | SCP-006/008–011, BKE-020–026, VAL-001/003/009/011 | Review CHG-023 test coverage, independent expectations/Random123 attribution, tolerances, resources, reporting and honest execution status. | Pending user review; scripts delivered but not executed. |

## 通用后端模块脚本（CHG-015）

用户已先后回传 51/64/94 项全部通过输出。下表原 51 项在 CHG-019 修改后均再次回归通过，见 [最新归档](test-results/2026-12-12-generic-backend-94-tests.md)（CHG-020）；不扩大为完整 JSBSim 或跨设备验收。CHG-021 公共数学导出与解析器修改后的回归另待执行。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-301 | NUM-001、BKE-014、VAL-001/011 | `packages/jsbsim_torch/tests/test_units.py`：已知换算、温标、dtype 和非法维度。 | 通过：用户输出，3 项，CHG-016。 |
| TST-302 | NUM-002～004/008、BKE-014、VAL-001/011 | `test_rotations.py`：已知轴、组合、逆变换、风轴及退化四元数。 | 通过：用户输出，4 项，CHG-016。 |
| TST-303 | NUM-010、BKE-006/014、VAL-001/011 | `test_tables.py`：节点、双线性解析解、夹紧/单节点、非法网格。 | 历史通过：5 项，CHG-016/020；CHG-021 同模块及导出扩展后待回归。 |
| TST-304 | FDM-001/002、FDM-010 属性子集、NUM-008、VAL-001/011 | `test_mass.py`：平行轴、完整惯量、偏心力矩、非法参数；不覆盖连续质量流。 | 通过：用户输出，6 项，CHG-016。 |
| TST-305 | FDM-003 子集、NUM-002/008、VAL-011 | `test_atmosphere.py`：干 ISA 参考点、分层连续、风速、低速和包线；非原生全设置对照。 | 通过：CHG-017 修改后 4 项由用户回归通过，CHG-018。 |
| TST-306 | FDM-008/009 子集、NUM-010、BKE-006/014、VAL-011 | `test_expressions.py`：通用函数/表、依赖、非法配置和定义域；不覆盖整机 XML。 | 历史通过：6 项，CHG-016/020；CHG-021 表解析重构与报告增补后待回归。 |
| TST-307 | FDM-006 子集、BKE-014、VAL-011 | `test_controls.py`：非对称映射、一阶导数/限速、正分段行程；不覆盖完整 FCS。 | 通过：CHG-019 修改后 4 项由用户回归通过，CHG-020。 |
| TST-308 | FDM-004/005 子集、NUM-002、BKE-014、VAL-011 | `test_aerodynamics_propeller.py`：气动系数轴/移矩、规定转速推力、功率、反扭矩和陀螺项。 | 通过：用户输出，5 项，CHG-016。 |
| TST-309 | NUM-005～008、FDM-001/002、SIM-001～008 确定性子集/011、BKE-002/003/005/013/014、VAL-001/003/011 | `test_simulation.py`：解析弹道/旋转、RK4 收敛、显式系统阶段、批次、重置、故障、快照、边界写入；无随机系统或 RL 验证。 | 通过：CHG-019 阶段回调分发修改后 14 项由用户回归通过，CHG-020。 |
| TST-310 | SIM-009、SCP-001、VAL-004 | `packages/jsbsim_torch/tools/benchmark.py`：无外力刚体物理吞吐、半批重置、CUDA 显存和硬件；不是完整机型/训练基准。 | 已编写，待用户选择运行；无性能数据或冻结门槛。 |

## 通用原生模块对照（CHG-017）

命令、来源、资源、容差和输出见 [14-native-module-reference.md](14-native-module-reference.md)。TST-311/314 已由用户运行通过（CHG-018）；原生 TST-312/313 仍待执行证据，合成格式测试不计为原生参考。

| 用例 | 覆盖需求 | 脚本及验收 | 状态 |
| --- | --- | --- | --- |
| TST-311 | FDM-003、NUM-001/008、BKE-014 | `tests/test_atmosphere_profiles.py`：默认保留、原生常数/温度节点、热力学关系和包线，4 项。 | 通过：用户输出，4 项，CHG-018。 |
| TST-312 | SCP-002/017/020、BKE-015 | `tools/export_reference.py`、`tools/native_reference/`：固定 commit、C++ 原生模块、无飞机、出处/构建日志。成功导出不代表数值比较通过。 | 已编写，未构建/执行。 |
| TST-313 | NUM-001～004/010、FDM-001/003/009 子集、BKE-015、VAL-002 | `validation/reference.py`：读取非空完整原生数据，按 SI、坐标和明确假设比较 12 项指标，保存环境、误差、失败索引和源码/数据摘要。 | 已编写，待用户生成数据后运行。 |
| TST-314 | SCP-006/011、BKE-015 | `tests/test_reference_validation.py`：9 项格式/出处/基线/非有限与超差拒绝测试，不执行原生生成器。 | 通过：用户输出，9 项，CHG-018；不等于原生对照通过。 |

## 通用组件组合（CHG-019）

契约、来源和复用见 [15-generic-composition.md](15-generic-composition.md)，命令/资源见 [测试说明](../packages/jsbsim_torch/tests/README.md)。下列新增 30 项及完整 94 项回归已由用户运行通过（CHG-020），历史证据保留。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-315 | BKE-013/014/016、NUM-005～008、FDM-001、SIM-001～005/007/011、VAL-001/003/011 | `test_composition.py`，13 项：命名布局/契约、闭式耦合解、float32、组合顺序、故障隔离/局部重置、快照重放和布局拒绝、当前质量/CG 更新与恢复。 | 通过：用户输出，13 项，CHG-020。 |
| TST-316 | BKE-014/016/018、FDM-006、SIM-004/005/011、VAL-001/003/011 | `test_actuator_bank.py`，7 项：异构一阶参数、限幅/越界恢复、所有权、非法/非有限输入、闭式阶跃和局部重置；不覆盖原生离散执行机构全链。 | 通过：用户输出，7 项，CHG-020。 |
| TST-317 | BKE-014/017、NUM-002/008、FDM-001/005/008 子集、VAL-001/011 | `test_effectors.py`，10 项：已知合力/移矩/力偶、任意方向、两种精度、每环境几何、有符号自由矩、物理分配矩阵、所有权及异常输入；无分配求解器或推进包线验收。 | 通过：用户输出，10 项，CHG-020。 |

## 通用三维查表（CHG-021）

来源、算法/网格边界、命令及资源见 [16-three-dimensional-tables.md](16-three-dimensional-tables.md) 和 [测试说明](../packages/jsbsim_torch/tests/README.md)。新增 22 项与共享代码修改后完整 116 项回归均未执行；原生参考工具未新增三维数据。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-318 | NUM-007/008/010、BKE-014/019、SIM-001～004/007/008 子集、VAL-001/011 | `test_tables_3d.py`，12 项：已知三线性多项式、非均匀/独立切片网格、逐片夹紧、广播/标量、单节点、非有限、查询梯度、float32、参数所有权及单/批一致；无原生或性能证据。 | 待用户运行。 |
| TST-319 | NUM-007/008/010、FDM-008/009、BKE-006/014/019、SIM-001/004/005/007/011 子集、VAL-001/003/011 | `test_expressions_3d.py`，10 项：严格三维 XML、lookup 顺序、负号/依赖、不同网格、两种精度/梯度、缺失/非法数据、来源报告与通用批量仿真/重置/重放；不覆盖整机 XML。 | 待用户运行。 |

## Generic feature verification scripts (CHG-022/023)

CHG-023 provides the following scripts, commands/resources in [contract 18](18-generic-verification.md), and a reporting runner. Methods are statically counted; no execution evidence exists for them. The user remains the execution owner. Public runtime changes also require regression of the existing 116 methods.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-320 | BKE-020, SIM-005/006/011 | test_random_streams.py, 8 methods: known answers/scalar oracle, identity/stream/episode/counter, reset/reorder, moments and invalid inputs. | Pending user execution. |
| TST-321 | BKE-021, FDM-003/011 | test_wind.py, 7 methods: steady/shear/cosine, OU moments/initialization, diagnostics and float32. | Pending user execution. |
| TST-322 | BKE-022, NUM-002/004/008, FDM-004/005 | test_auxiliary.py, 6 methods: point flow/frames, Mach/rates, pure reads and invalid inputs. | Pending user execution. |
| TST-323 | BKE-023, FDM-001/002/005/013 | test_shaft.py, 8 methods: torque/load, arbitrary axes/spin, carrier inertia, integrated momentum/work and envelope. | Pending user execution. |
| TST-324 | BKE-024, FDM-006/009 | test_systems.py, 10 methods: analytical state-space/discrete conversion, PID, delay, deadband/hysteresis. | Pending user execution. |
| TST-325 | BKE-024, NUM-005/006, SIM-004/005/007/011 | test_sampled_simulation.py, 8 methods: timing/hold, pre-update reads, rollback, reset/replay and schedule identity. | Pending user execution. |
| TST-326 | BKE-025, FDM-008, SIM-004/005/007/011 | test_parameters.py, 6 methods: candidate validation/atomic rejection, reset boundary, row isolation and live references. | Pending user execution. |
| TST-327 | BKE-020–025, FDM-008/009, SIM-001–008/011 | test_model_assembly.py, 13 methods: all factories, function/parameter bindings, independent builds, episodes and combined checkpoints. | Pending user execution. |
| TST-328 | BKE-026, FDM-007, BKE-008 | test_initialization.py, 8 methods: offline provenance/digests, units/frames/attitude/identity, broadcast and named history. | Pending user execution. |
| TST-329 | SCP-006/010/011, VAL-009/011, BKE-020–026 | tools/verify_generic.py: full/selected discovery, actual execution, explicit device, strict status/logs, environment/source records and source-change detection. No separate unittest method is counted. | Pending user execution. |
