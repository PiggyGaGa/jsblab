# 需求与测试计划

CHG-044/045: **Milestone 1 Passed**. CPU and CUDA checks passed. The corrected TST-109 isolated probe Passed after two initial failures at the package-location assertion. TST-228/229 Passed static review. [Milestone 1 evidence](test-results/2026-12-12-milestone1.md).

CHG-037: **245/245 CUDA methods Passed** on NVIDIA GeForce RTX 3060 in 38.018 s with zero failures, errors, or skips. [Archived CUDA report/log](test-results/2026-12-12-fuel-cuda-verification.md) records matching unchanged sources with the [31/245 CPU runs](test-results/2026-12-12-fuel-cpu-verification.md). CHG-044 subsequently passed the post-fuel constant-mass native regression.

Latest result, CHG-034: **both CPU/CUDA float32 native reports Passed all 12 metrics**. The complete TST-334 CPU/CUDA x float32/float64 matrix is **4/4 Passed**, with zero failed/nonfinite elements, original tolerances and matching native-reference/backend digests. [Complete matrix, archived reports and errors](test-results/2026-12-12-native-comparison-matrix.md). The planned CUDA/native execution stage is complete for the declared native subset and recorded RTX 3060. No assistant verification or code/dependency/tolerance change; manual review, isolated installation, performance and additional native-module coverage remain separate.

Earlier results, CHG-031: all 214 CUDA methods Passed on NVIDIA GeForce RTX 3060 in 32.540 s, and corrected native generation TST-312 Passed with attributed v1.3.3 data. [Reports, reference and logs](test-results/2026-12-12-cuda-and-native-generation.md). The CUDA Python source-set digest matches the complete CPU run; the corrected C++ helper has separate provenance.

Historical CHG-030 records the failed protected-constant compilation and its fix. [Failed log and diagnosis](test-results/2026-12-12-native-export-build-failed.md) remain unchanged; CHG-031 verifies the corrected helper's generation stage.

Latest result, CHG-028: **all 214 methods Passed in one complete CPU regression**, unittest duration 12.573 s. [Archived report and log](test-results/2026-12-12-generic-backend-214-tests.md) record Python 3.10.12, Torch 2.14.1+cu130, unchanged sources and zero failures/errors/skips. This includes all previous 190 methods, 24 contact methods, the corrected overflow fixture and shared assembly/exports. The recorded source digest matches the earlier 24-method contact run. TST-301–309/311/314–328/330–332 have current CPU pass evidence; TST-329 full-run reporting is evidenced. The assistant did not run verification. Native TST-312/313, benchmark TST-310, isolated/CUDA and manual reviews remain separate.

Earlier result, CHG-027: all 24 contact methods Passed on CPU in 5.539 s. [Targeted report and log](test-results/2026-12-12-contact-24-tests.md). Full discovery contains 214 methods and generic selection 98; current complete CPU pass evidence is CHG-028.

Earlier result, CHG-025: all eight TST-325 CPU methods passed, verifying the corrected overflow fixture. See [targeted report and log](test-results/2026-12-12-sampled-simulation-8-tests.md). The [earlier full run](test-results/2026-12-12-generic-backend-190-tests-failed.md) remains Failed with 189 individual passes and one fixture error. CHG-028 subsequently verifies those 190 methods together with the contact increment. Recorded versions are not installation pins; CUDA was not tested. Historical 51/64/94 records remain unchanged. The user executes verification; the assistant did not rerun it.

CHG-017 新增显式大气 profile、离线原生数据及比较工具。本轮 64 项覆盖新增 13 项和共享初始化修改后的回归；TST-312 原生构建/导出、TST-313 数值对照尚无用户执行证据，不能由单元测试通过替代。

CHG-019 新增命名连续组件、执行机构组和力系组合。CHG-020 已记录 TST-315～317 共 30 项及原有 64 项回归全部通过，包含公共导出、controls 和 Simulation 回调分发修改后的验证。契约见 [第 15 号文档](15-generic-composition.md)。人工审阅、原生对照、设备覆盖和性能仍单独验收。

CHG-021 新增三维查表和函数 XML 切片导入，TST-318/319 共 22 项及共享导出/解析修改后的完整回归预计 116 项，均待用户运行。上述 94 项结果仅对应 CHG-020，不自动适用于本轮修改。契约见 [第 16 号文档](16-three-dimensional-tables.md)。

CHG-023 delivered 74 methods for TST-320–328 and runner TST-329. CHG-024 records 73 of those passing and one TST-325 fixture error, together with all existing 116 methods passing. CHG-025 records all eight corrected TST-325 methods passing. Those individual CPU results apply to their respective recorded source snapshots. See [verification contract 18](18-generic-verification.md) and [implementation status](implementation-status.md).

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
| TST-102 | FDM-003～009、SCP-002、VAL-002 | 通用模块及后续目标模型的原生数值对照。 | TST-312 generation Passed, CHG-031; TST-313/334 exported CPU/CUDA float32/float64 subset Passed, CHG-032–034. Complete aircraft and other native-module comparisons remain outside this subset. |
| TST-103 | SIM-001–008, ENV-001–008, RL-003–005, SCP-013, VAL-003 | Batch, reset, random streams, termination semantics, and rollout compatibility. | Backend subset TST-309 and all 23 environment/PPO methods TST-339–346 Passed, CHG-044. |
| TST-104 | SIM-009, SCP-001, VAL-004 | Throughput and accelerator memory at declared simulation, sampling, and training workloads. | Generic zero-wrench benchmark TST-310 Passed on CPU/CUDA, CHG-044. Aircraft and training workloads remain Planned. |
| TST-105 | RL-001～008、APP-001～002、SCP-013、VAL-005 | 原生批量环境经 rsl-rl 适配完成 PPO 训练闭环和任务指标验证。 | 计划（脚本未实现）。 |
| TST-106 | RL-007、RL-009、VAL-006 | 恢复等级和策略导出一致性。 | 计划（脚本未实现）。 |
| TST-107 | SCP-006～007、VAL-007 | 文档状态、模型来源及许可证人工审阅。 | 计划（待首版交付）。 |
| TST-108 | APP-003～007、FDM-010～013、VAL-008 | 后续机型与任务扩展、鲁棒性评估。 | 计划（脚本未实现）。 |
| TST-109 | SCP-014, BKE-001/003/008/010, ARC-009, VAL-010 | Independently install the backend, load a generic model, advance two rows, and partially reset. | Corrected probe Passed, 1/1, CHG-045. Both original failures are retained under CHG-044. |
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
| TST-216 | SCP-018、SCP-011 | 人工审阅 commit 标题/正文为英语、提交范围与需求一致；Git 检查确认第三方克隆和本地环境未进入提交，提交后读取历史与工作区状态。 | CHG-037: requested English commit covers tested backend, requirements and evidence; unrelated jsblab files remain outside its scope. Resulting commit identity is recorded in Git history, separate from functional acceptance. |
| TST-217 | SCP-019、SCP-011/018 | 人工读取 Git 状态和分支指向，确认已创建并切换 develop，规则变更在 develop 提交，main 保持原提交，且无 codex/ 前缀；后续编辑/提交前确认分支。 | develop 已从 66fffbd 创建并切换；提交结果以 Git 历史为证据，不代表功能测试通过。 |
| TST-218 | SCP-011/013、ENV-001、RL-001/011、ARC-006、DEC-014、VAL-009 | 人工审阅 CHG-014 文档差异：说明直接围绕原生 PyTorch 环境和 rsl-rl 组织，清除历史候选接口及其排除说明，保留需求编号、JSBGym 参考来源和终止/截断/自动重置语义。 | 文档已修订，待用户审阅；未运行测试或项目逻辑。 |
| TST-219 | SCP-020、BKE-013/014、DEC-021、VAL-009 | 审阅通用后端无特定机型参数/固定动作或观测维数，当前契约、支持限制和模块/用例一致；第 12 号文档为后续案例，不能据此宣称各类飞机已可训练。 | 文档及代码已编写，待用户审阅；未执行项目逻辑。 |
| TST-220 | SCP-002/006/010/011/017/020、BKE-015、VAL-002/009 | 审阅参考源码固定完整提交、原生公共模块调用、无机型/训练热路径依赖、出处与单位、默认 ISA 保留及工具/数值验收边界。 | 静态说明与代码已交付，待用户审阅；未构建或执行。 |
| TST-221 | SCP-008～011/020、BKE-013/014/016～018、DEC-023、VAL-009 | 审阅命名布局、同阶段只读组件、当前质量参数与快照身份、物理单位、连续执行机构近似、力系移矩及成熟功能复用；无机型或隐式历史。 | CHG-019 代码和第 15 号文档已编写，待用户审阅。 |
| TST-222 | SCP-008～011/017/020、NUM-010、BKE-006/014/019、DEC-024、VAL-009 | 审阅三维表独立切片网格/夹紧、固定参数所有权、查询梯度、填充开销、严格 XML 维数/属性限制、正式源码与复用依据。 | CHG-021 代码与第 16 号文档已编写，待用户审阅。 |
| TST-223 | SCP-008–012/017/020, BKE-020–026, DEC-025, VAL-009 | Review explicit random/sampled lifecycle, rotor inertia/reaction, strict model/parameter/initial-state interfaces, reuse, original testing deferral and the separate status ledger. | Pending user review; declared CPU method coverage Passed, CHG-028. CHG-023 script delivery is reviewed under TST-224. |
| TST-224 | SCP-006/008–011, BKE-020–026, VAL-001/003/009/011 | Review test coverage, independent expectations/attribution, tolerances/resources, reporting and failed/targeted/full regression evidence. | Pending user review; CHG-024–028 failure/fix, targeted and complete CPU evidence archived. |
| TST-225 | SCP-006/008–011/017/020, BKE-027–029, FDM-012, DEC-026, VAL-009 | Review plane/NED/material-time conventions, penalty/contact/friction envelope, immutable configuration, current-CG lifecycle, mature reuse/reference blobs, independent expectations and user commands/resources. | Pending user review, CHG-026. No executable check is added for documentation review. |
| TST-226 | SCP-002/006/008–011/017/020, BKE-002/005/015, VAL-002/009 | Review CUDA/native workflow ordering, execution ownership, exact baseline, existing-tool reuse, outputs/resources, unchanged tolerances and limited reference scope. | Pending user review, CHG-029. Documentation-only; no new executable script. |
| TST-227 | SCP-006/008–011/017/020, BKE-030–032, FDM-010, DEC-027, VAL-009 | Review dry/gross convention, fixed-distribution co-moving mass flux, CG-label vs material velocity, stage lifecycle/rollback/identity, reserve/shortage/roundoff, source/reuse and independent test/resources. | Pending user review, CHG-035. Documentation-only review; no additional executable script. |

## 通用后端模块脚本（CHG-015）

用户已先后回传 51/64/94 项全部通过输出。下表原 51 项在 CHG-019 修改后均再次回归通过，见 [最新归档](test-results/2026-12-12-generic-backend-94-tests.md)（CHG-020）；不扩大为完整 JSBSim 或跨设备验收。CHG-021 公共数学导出与解析器修改后的回归另待执行。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-301 | NUM-001、BKE-014、VAL-001/011 | `packages/jsbsim_torch/tests/test_units.py`：已知换算、温标、dtype 和非法维度。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-302 | NUM-002～004/008、BKE-014、VAL-001/011 | `test_rotations.py`：已知轴、组合、逆变换、风轴及退化四元数。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-303 | NUM-010、BKE-006/014、VAL-001/011 | `test_tables.py`：节点、双线性解析解、夹紧/单节点、非法网格。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-304 | FDM-001/002、FDM-010 属性子集、NUM-008、VAL-001/011 | `test_mass.py`：平行轴、完整惯量、偏心力矩、非法参数；不覆盖连续质量流。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-305 | FDM-003 子集、NUM-002/008、VAL-011 | `test_atmosphere.py`：干 ISA 参考点、分层连续、风速、低速和包线；非原生全设置对照。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-306 | FDM-008/009 子集、NUM-010、BKE-006/014、VAL-011 | `test_expressions.py`：通用函数/表、依赖、非法配置和定义域；不覆盖整机 XML。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-307 | FDM-006 子集、BKE-014、VAL-011 | `test_controls.py`：非对称映射、一阶导数/限速、正分段行程；不覆盖完整 FCS。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-308 | FDM-004/005 子集、NUM-002、BKE-014、VAL-011 | `test_aerodynamics_propeller.py`：气动系数轴/移矩、规定转速推力、功率、反扭矩和陀螺项。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-309 | NUM-005～008、FDM-001/002、SIM-001～008 确定性子集/011、BKE-002/003/005/013/014、VAL-001/003/011 | `test_simulation.py`：解析弹道/旋转、RK4 收敛、显式系统阶段、批次、重置、故障、快照、边界写入；无随机系统或 RL 验证。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-310 | SIM-009, SCP-001, VAL-004 | `packages/jsbsim_torch/tools/benchmark.py` records zero-wrench throughput, half-batch reset, CUDA memory, and hardware. | Passed on CPU and CUDA with zero faulty rows, CHG-044. |

## 通用原生模块对照（CHG-017）

Commands, sources, resources, tolerances and outputs are in [contract 14](14-native-module-reference.md) and [workflow 20](20-cuda-native-verification.md). TST-311/314 Passed on CPU/CUDA, CHG-028/031. Native generation TST-312 Passed, CHG-031; TST-313/334 all four CPU/CUDA float32/float64 cells each Passed all 12 metrics, CHG-032–034. Synthetic format tests remain separate from native data/evidence.

| 用例 | 覆盖需求 | 脚本及验收 | 状态 |
| --- | --- | --- | --- |
| TST-311 | FDM-003、NUM-001/008、BKE-014 | `tests/test_atmosphere_profiles.py`：默认保留、原生常数/温度节点、热力学关系和包线，4 项。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-312 | SCP-002/017/020、BKE-015 | `tools/export_reference.py`、`tools/native_reference/`：固定 commit、C++ 原生模块、无飞机、出处/构建日志。成功导出不代表数值比较通过。 | Passed generation after protected-constant fix, CHG-031. Successful helper build/export, final data and build log archived. Earlier failure retained in CHG-030. |
| TST-313 | NUM-001～004/010、FDM-001/003/009 子集、BKE-015、VAL-002 | `validation/reference.py`：读取非空完整原生数据，按 SI、坐标和明确假设比较 12 项指标，保存环境、误差、失败索引和源码/数据摘要。 | Passed all four CPU/CUDA float32/float64 cells: 12/12 metrics each, zero failed/nonfinite elements, CHG-032–034. Limited to the declared native cases/hardware. |
| TST-314 | SCP-006/011、BKE-015 | `tests/test_reference_validation.py`：9 项格式/出处/基线/非有限与超差拒绝测试，不执行原生生成器。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## 通用组件组合（CHG-019）

契约、来源和复用见 [15-generic-composition.md](15-generic-composition.md)，命令/资源见 [测试说明](../packages/jsbsim_torch/tests/README.md)。下列新增 30 项及完整 94 项回归已由用户运行通过（CHG-020），历史证据保留。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-315 | BKE-013/014/016、NUM-005～008、FDM-001、SIM-001～005/007/011、VAL-001/003/011 | `test_composition.py`，13 项：命名布局/契约、闭式耦合解、float32、组合顺序、故障隔离/局部重置、快照重放和布局拒绝、当前质量/CG 更新与恢复。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-316 | BKE-014/016/018、FDM-006、SIM-004/005/011、VAL-001/003/011 | `test_actuator_bank.py`，7 项：异构一阶参数、限幅/越界恢复、所有权、非法/非有限输入、闭式阶跃和局部重置；不覆盖原生离散执行机构全链。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-317 | BKE-014/017、NUM-002/008、FDM-001/005/008 子集、VAL-001/011 | `test_effectors.py`，10 项：已知合力/移矩/力偶、任意方向、两种精度、每环境几何、有符号自由矩、物理分配矩阵、所有权及异常输入；无分配求解器或推进包线验收。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## 通用三维查表（CHG-021）

来源、算法/网格边界、命令及资源见 [16-three-dimensional-tables.md](16-three-dimensional-tables.md) 和 [测试说明](../packages/jsbsim_torch/tests/README.md)。新增 22 项与共享代码修改后完整 116 项回归均未执行；原生参考工具未新增三维数据。

| 用例 | 覆盖需求 | 脚本与有效验收范围 | 状态 |
| --- | --- | --- | --- |
| TST-318 | NUM-007/008/010、BKE-014/019、SIM-001～004/007/008 子集、VAL-001/011 | `test_tables_3d.py`，12 项：已知三线性多项式、非均匀/独立切片网格、逐片夹紧、广播/标量、单节点、非有限、查询梯度、float32、参数所有权及单/批一致；无原生或性能证据。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-319 | NUM-007/008/010、FDM-008/009、BKE-006/014/019、SIM-001/004/005/007/011 子集、VAL-001/003/011 | `test_expressions_3d.py`，10 项：严格三维 XML、lookup 顺序、负号/依赖、不同网格、两种精度/梯度、缺失/非法数据、来源报告与通用批量仿真/重置/重放；不覆盖整机 XML。 | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## Generic feature verification scripts (CHG-022/023)

CHG-024/025 user evidence records the original failed full run and corrected targeted pass. CHG-028 now verifies all these groups and the contact increment together in a complete successful 214-method CPU run. Preserve earlier records as history; the user remains the execution owner.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-320 | BKE-020, SIM-005/006/011 | test_random_streams.py, 8 methods: known answers/scalar oracle, identity/stream/episode/counter, reset/reorder, moments and invalid inputs. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-321 | BKE-021, FDM-003/011 | test_wind.py, 7 methods: steady/shear/cosine, OU moments/initialization, diagnostics and float32. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-322 | BKE-022, NUM-002/004/008, FDM-004/005 | test_auxiliary.py, 6 methods: point flow/frames, Mach/rates, pure reads and invalid inputs. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-323 | BKE-023, FDM-001/002/005/013 | test_shaft.py, 8 methods: torque/load, arbitrary axes/spin, carrier inertia, integrated momentum/work and envelope. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-324 | BKE-024, FDM-006/009 | test_systems.py, 10 methods: analytical state-space/discrete conversion, PID, delay, deadband/hysteresis. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-325 | BKE-024, NUM-005/006, SIM-004/005/007/011 | test_sampled_simulation.py, 8 methods: timing/hold, pre-update reads, rollback, reset/replay and schedule identity. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-326 | BKE-025, FDM-008, SIM-004/005/007/011 | test_parameters.py, 6 methods: candidate validation/atomic rejection, reset boundary, row isolation and live references. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-327 | BKE-020–025, FDM-008/009, SIM-001–008/011 | test_model_assembly.py, 13 methods: all factories, function/parameter bindings, independent builds, episodes and combined checkpoints. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-328 | BKE-026, FDM-007, BKE-008 | test_initialization.py, 8 methods: offline provenance/digests, units/frames/attitude/identity, broadcast and named history. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-329 | SCP-006/010/011, VAL-009/011, BKE-020–029 | tools/verify_generic.py: full/selected discovery, actual execution, explicit device, strict status/logs, environment/source records and source-change detection. No separate unittest method is counted. | Complete CPU discovery/success/artifacts evidenced, CHG-028; earlier failure/selected success retained under CHG-024/025/027. Other runner/device/infrastructure branches remain pending. |

## Ground contact verification (CHG-026)

The user executed all 24 methods successfully on CPU, CHG-027, then all 214 methods together, CHG-028. No assistant imports, tests, simulations or benchmarks were run. [Contract 19](19-generic-ground-contact.md) specifies formulas, independent analytical/energy expectations, tolerances, supported envelope, commands/resources and output locations. Full shared-package CPU regression Passed. This does not accept complete native landing gear or arbitrary stable contact parameters.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-330 | BKE-027, NUM-002/004/008, FDM-008/012, SIM-001/004/011 | test_terrain.py, 6 methods: signed/sloped/translating planes, per-row times/heights, copied configuration/owned readouts, invalid query isolation, float32 and structural checks. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-331 | BKE-028, NUM-002–005/007/008, FDM-001/002/012, SIM-001/004/011 | test_contact.py, 9 methods: unilateral compression/rebound, friction work/bound, slopes, moving material, rotational flow, CG/datum/frame transforms, row diagnostics, ownership, float32/batch and invalid parameters. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-332 | BKE-029, BKE-025, FDM-001/002/008/012, NUM-005–008, SIM-001–008/011, VAL-001/003/011 | test_contact_simulation.py, 9 methods: static support, exact loaded oscillator/refinement, drop energy/refinement, translating support, separated ballistic path, partial reset/checkpoint/batch, current CG, fault quarantine and strict config identity. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## CUDA/native stage (CHG-029)

These acceptance items reuse existing scripts and add no unittest methods. CHG-029 originally contained 214 methods; current full discovery is 245. Commands, order, fixed scope, per-cell criteria/resources and evidence retention are in [workflow 20](20-cuda-native-verification.md) and [fuel contract 21](21-fuel-and-variable-mass.md). Native export TST-312 and comparison TST-313 remain independent from unit-test passes and from each other.

| Test | Requirements | Acceptance / existing tools | Status |
| --- | --- | --- | --- |
| TST-333 | BKE-002/005/030–032, NUM-001–008/010, declared FDM/SIM subsets, VAL-001/003/011, SCP-006/010/011 | verify_generic.py --device cuda:0: all current 245 methods completed with no failure/error/skip/expected failure/unexpected success, passed status, unchanged sources and actual CUDA; retain log/report/device metadata. | Passed: 245/245 on cuda:0 / NVIDIA GeForce RTX 3060, CHG-037; unchanged recorded sources match CPU and current files. Historical CHG-031 evidence retained. |
| TST-334 | BKE-015, NUM-001–004/010, FDM-001/003/009 subsets, VAL-002, SCP-002/006/010/011/017 | Existing native exporter and validation.reference; one fixed attributed dataset, 12 metrics independently passing for CPU/CUDA x float32/float64, matched reference digest and explicit device/dtype. Native generation prerequisite is TST-312; individual numerical comparisons are TST-313. | Passed: 4/4 cells, 12/12 metrics each. Float64 CHG-032/033, float32 CHG-034; common reference/backend digests and original tolerances. |

TST-329's fuel selectors and full CPU/CUDA discovery/reporting are evidenced by CHG-036/037. TST-313/334's post-fuel constant-mass native regression Passed in all four device/precision cells, CHG-044. Earlier native passes retain their recorded source scope. Native comparison coverage here is the exported constant-mass subset.

## Fuel and variable-mass verification (CHG-035)

All 31 methods Passed on CPU and within full 245-method CPU/CUDA regressions, CHG-036/037. Generic selection contains 129 methods in sixteen files. The user executed verification; no assistant imports/tests/simulations/benchmarks were run. Contract 21 defines fixed-distribution co-moving-removal assumptions, capacity/reserve, dry/gross semantics, equations and tolerances. Declared device coverage does not accept complete FDM-010 or native FGTank equivalence.

| Test | Requirements | Planned acceptance | Status |
| --- | --- | --- | --- |
| TST-335 | BKE-030, FDM-008/010, NUM-007/008, SIM-001/004/011 | test_fuel.py, 8 methods: rate/availability/reserve/shortage, refill mass accounting, numeric projection budget, ownership, invalid rows/materials/metadata, dtype and batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-336 | BKE-031, FDM-001/002/010, NUM-002–008, SIM-001/004/011, VAL-001/003 | test_dynamic_mass.py, 7 methods: analytical gross properties/rates, intrinsic inertia/finite differences, open-system linear/angular momentum flux, CG kinematics, exact no-flow reduction, diagnostics/datum/dtype/batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-337 | BKE-032, BKE-013/016, FDM-001/002/010, NUM-005–008, SIM-001–008/011, VAL-001/003/011 | test_fuel_simulation.py, 9 methods: fixed-datum CG motion, logarithmic variable-mass force/torque, depletion, per-physics demand, rollback, partial reset/replay, invalid state/checkpoint transactions and owned gross/base/rate readouts. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |
| TST-338 | BKE-025/026/030–032, FDM-007/008/010, NUM-002/007/008, SIM-001/004/005/007/011 | test_fuel_assembly.py, 7 methods: dry/gross initial values/current-CG loads, per-row contents/environment velocities, fuel/mass/function signals, combined checkpoints/identity, explicit initial state, schema rejection and float32 batch. | Passed in complete CPU and RTX-3060 CUDA regressions (245 methods each), CHG-036/037. |

## Initial jsblab environment port (CHG-038)

[Contract 22](22-jsblab-environment.md) records the copied source blobs, command,
CPU resource estimate, and output location. The current tests use a synthetic
model through the public runtime API.

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-228 | SCP-006/008/011/012/014/020, ARC-005/007/011, VAL-009 | Review mjlab copy provenance, license notices and package metadata, dependency direction and requirement coverage. | Passed static review, CHG-045. |
| TST-339 | ENV-001–007/011, SIM-001/004–008, ARC-004/005, VAL-003 | Five native tests cover analytical held-action motion, reward sums, mixed endings and finite horizons, final observations, isolated resets/faults, and action validation. | Passed on CPU, 5/5, CHG-040. |
| TST-340 | ENV-001/005/006, RL-001/003/004/011, SCP-013, ARC-006, VAL-003 | Two tests cover public VecEnv metadata, group layout, done/timeout/final observations, and held observations copied by rsl-rl rollout storage. | Passed on CPU, 2/2, CHG-040. |

The synthetic RL-005 value-target checks now use TST-345. C172 training
acceptance TST-105 remains part of Milestone 2.

CHG-039: the first invocation **Failed during discovery** because the relative
start directory was resolved from `thirdparty/`. Zero methods ran.
[Original traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log).

CHG-040: the user ran the corrected command. **All seven methods Passed** on
CPU in 0.078 s of unittest time, with zero failures, errors, or skips.
[CPU test log](test-results/2026-12-12-jsblab-env-cpu.log).

## Milestone 1 action and reset composition (CHG-041)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-229 | SCP-020/021, VAL-009/010/011, DEC-028 | Review generic milestone boundaries, C172P demonstration scope, source-copy records, and traceability. | Passed static review, CHG-045. |
| TST-341 | ENV-001/002/007, RL-003, ARC-004/005, VAL-003 | Three methods for named/vector control order and units, fixed channels, clipping, held commands, row history, invalid mappings, and nonfinite input handling. | Passed on CPU, 3/3, CHG-044. |
| TST-342 | ENV-006–009, SIM-004–006/011, ARC-004/005, VAL-003/011 | Three methods for stable random resets across row order and reset modes, explicit state precedence, owned defaults, and invalid-candidate isolation. | Passed on CPU, 3/3, CHG-044. |

The TST-339/340 CHG-040 evidence is historical. The updated source regression Passed in CHG-044.

## Milestone 1 observation processing (CHG-042)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-343 | SCP-012/021, ENV-003/006/007/010, RL-003/004/010, ARC-004–006, VAL-003 | Three tests cover fixed-lag history with analytical samples, cache stability and wraparound, row-local manual and automatic backfill, ownership of final snapshots, and fault detection despite delay. | Passed on CPU, 3/3, CHG-044. |
| TST-344 | SCP-008/021, ENV-003/007/008/010, SIM-006, RL-006, VAL-003 | Three tests cover uniform and Gaussian replay by identity, physics tick and episode, corruption disabled for evaluation, processing order, and invalid configurations. | Passed on CPU, 3/3, CHG-044. |

TST-339–344 contribute 19 of the 23 methods in the
[Milestone 1 CPU command](23-generic-milestone.md#user-run-verification).

## Milestone 1 acceptance suite (CHG-043)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-345 | ENV-005/006, RL-003–005/010, ARC-006, VAL-003 | Three tests verify numerical targets for true ends, timeouts, and continuing rows, reject missing final observations for timeouts, and preserve the GRU critic state of continuing rows. | Passed on CPU, 3/3, CHG-044. |
| TST-346 | SCP-013/021, RL-001/002/003, ARC-006, VAL-003/005 | One synthetic batch completes a public rsl-rl runner update and changes finite actor parameters. | Passed on CPU, 1/1, CHG-044. |
| TST-109 | SCP-014, BKE-001/003/008/010, ARC-009, VAL-010 | Verify the independently installed wheel and absence of jsblab and rsl-rl, load the generic JSON model, step two rows, and partially reset. | Corrected probe Passed, 1/1, CHG-045. |
| TST-310 | SIM-009, SCP-001, VAL-004 | CPU and CUDA modes record the declared zero-wrench benchmark and verify zero faulted rows. | Passed on CPU and CUDA, CHG-044. |
| TST-313/334 | BKE-015, SCP-002/021, VAL-002 | Both CPU and CUDA modes compare float32 and float64 to the shared archived JSBSim reference. All 12 metrics must pass per cell. | Passed all 4 cells, 12/12 metrics each, CHG-044. Historical passes retained. |

The [acceptance suite](23-generic-milestone.md#user-run-verification) also
runs the 245-method backend regression on CPU and CUDA and the 23-method
environment/PPO suite on CPU. The suite outcomes and TST-228/229 review
findings are recorded in the [closure evidence](test-results/2026-12-12-milestone1.md).

## Milestone 2 aircraft asset ownership (CHG-046)

| Test | Requirements | Acceptance | Status |
| --- | --- | --- | --- |
| TST-230 | SCP-007/012/014/021, FDM-007–009, ARC-011, BKE-012 | Review the documented mjlab reference, jsblab's ownership and selection of aircraft XML, and the standalone backend's caller-supplied model interface. TST-112 covers real XML loading and baseline provenance. | Pending user review. Manual review. |
