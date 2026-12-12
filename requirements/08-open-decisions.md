# 待确认决策

下表记录技术选择。最新 DEC-021 确认通用功能先行、当前不实现特定机型；DEC-001/002/019 的既有资料转为后续对照案例。实现选择与测试通过分别记录。

DEC-015/016 已确认同仓双包和训练优先原则；DEC-003 的具体兼容清单、DEC-012 的具体机型/任务顺序仍需在该原则下细化。

## 决策清单

| 编号 | 决策 | 建议起点与选项 | 影响 |
| --- | --- | --- | --- |
| DEC-001 | 后续机型与模型来源 | 当前不实现机型；第 12 号文档保留本地 C172/c172p 的来源及闭包作为后续候选案例。具体接入顺序在通用基础之后确定。 | SCP-020、FDM-004～010、APP-010、BKE-012。 |
| DEC-002 | 后续任务与控制层级 | 当前不实现任务；此前 Heading/TurnHeading、STANDARD、3 动作/11 观测等仅保留为案例语义，不固定通用接口维数或频率。 | SCP-020、APP-010、ENV-013/014、TST-111。 |
| DEC-003 | JSBSim 兼容策略 | 建议先支持首批模型用到的 XML/属性/组件子集，逐步扩大到功能覆盖；需确认是否要求现有模型无修改导入。 | 导入器、属性映射、模型重实现工作量及兼容声明。 |
| DEC-004 | 地理模型与坐标 | 当前实现固定非旋转局部 NED、FRD；全球坐标/地球旋转后续扩展。明确不宣称原生全球传播等价，见第 13 号文档。 | NUM-002/004/009、TST-302/309。 |
| DEC-005 | 数值方案与精度 | 当前实现 RK4、Hamilton wxyz、float32/float64、可配置 dt/整数子步；用户已运行当前模块解析标准并通过（CHG-016），设备/版本未确认，原生轨迹门槛另定。 | NUM-003/005～008、TST-301～309。 |
| DEC-006 | rsl-rl 兼容范围与接口 | 训练框架已确定为 rsl-rl；待确定其最低能力要求、必要兼容范围、观测接口、自动重置及超时处理。优先稳定公共接口，实验单独记录实际版本。 | SCP-009/013、ENV-001/005/006、RL-001/003～005。 |
| DEC-007 | 目标平台与性能 | 建议 Linux + CPU 调试 + NVIDIA CUDA 训练；需指定 GPU/显存、目标环境数、吞吐、相对基线和时间预算。 | SIM-002/009、VAL-004，后续安装与依赖。 |
| DEC-008 | 随机数与恢复等级 | 建议固定环境身份下随机流可独立重放；需决定改变批次/重排后的序列要求及是否要求精确仿真续跑。 | SIM-006/011、RL-007、复现成本。 |
| DEC-009 | 策略导出与应用接口 | 首版选择一种导出格式，如 ONNX 或独立 PyTorch 推理包；外部飞控连接另设范围。 | RL-009、部署元数据及 APP-009。 |
| DEC-010 | 验收数据与统计标准 | 指定误差阈值、飞行包线、长时仿真时长、训练种子数、成功率/控制误差门槛及评估集。 | VAL-001～006、APP 评估，决定能否正式验收。 |
| DEC-011 | 可微与优化边界 | 建议首版以无梯度高吞吐采样为目标；若要求端到端可微，需定义覆盖模块和不可微事件处理。 | 状态更新方式、接触/重置、编译与内存成本。 |
| DEC-012 | 扩展顺序 | 确认固定翼、多旋翼、VTOL、起降、视觉、多机和多 GPU 的优先顺序。 | P1/P2 路线和后续阶段范围。 |
| DEC-013 | 项目与资产许可证 | 确认本仓库许可证，以及 JSBSim 代码重用/模型文件/第三方资产的使用方式。 | SCP-007、发布与贡献规则；本轮不擅自添加许可证。 |

## 建议评审顺序

先审阅第 13 号文档并由用户运行通用模块测试，再细化原生参考对照、性能目标及后续机型/任务。第 12 号案例不阻塞通用后端。

需求、实现授权和测试通过分别记录。通用模块已有用户回传的 51 项通过证据（CHG-016）；不据此扩大到具体机型、训练任务或原生兼容验收。

## 已确认范围决策

### DEC-014：以 rsl-rl 为训练适配目标

- 状态：用户已确认训练目标，并在 CHG-014 要求文档直接围绕该目标组织。
- 结论：交付原生 PyTorch 批量环境和 rsl-rl 薄适配层，依赖、接口及验收围绕其公共 VecEnv 契约组织。
- 理由：聚焦训练目标，遵循用户简化依赖与复用成熟能力的约束。
- 受影响需求：SCP-013、ENV-001、RL-001/011、ARC-006、VAL-003/009。
- 关联审阅：TST-203/204/206/218；未来行为验证为 TST-103/105，本轮未运行。
- 边界：环境自身保留终止/截断/自动重置/最终观测语义；rsl-rl 环境适配尚未实施，通用后端实现授权见 DEC-021。

### DEC-015：初期同仓双包，后端独立，接口稳定后评估拆仓

- 状态：用户已确认。来源：对上一轮同仓双包及后续拆仓建议的认可“上述建议可以落实”。
- 结论：同仓维护 jsbsim_torch 独立仿真后端和 jsblab 训练环境；后端独立安装/运行，不依赖上层或 RL。后端接口稳定、独立验收且确有独立使用需求后再评估拆仓，当前不创建额外仓库。
- 依赖方向：jsblab → jsbsim_torch → PyTorch；jsblab 训练侧另接 rsl-rl。后端公开接口是跨包边界，不通过相对路径或私有缓存耦合。
- 影响：SCP-014、ARC-009、BKE-001/010、VAL-010；审阅 TST-207、未来运行 TST-109。
- 细节：packages 下维护两个成员；后续 DEC-017 已确认使用 uv workspace，发行名为 jsbsim-torch 和 jsblab，精确物理接口仍待确定。

### DEC-016：jsbsim_torch 功能优先服务并行训练

- 状态：用户已确认。来源：“jsbsim_torch的功能优先实现并行训练需要的功能”。
- 结论：从首个实现起采用批量状态与运算语义，优先基础物理、首批机型必要的气动/推进/执行机构、局部重置、每实例参数、数值可靠性和设备驻留；完整 JSBSim 覆盖不作为训练前置。
- 复用：原生 JSBSim 配平/参考数据优先作为离线能力使用，成熟工具能满足需求则复用；仅新增需要的 Torch 热路径与连接语义。
- 影响：SCP-015、ARC-010、BKE-002～009、FDM-001～014、SIM-001～009；审阅 TST-208、未来验证 TST-101～104。
- 边界：不得忽略首批模型必要依赖，也不得降低精度以制造吞吐数字；具体机型、任务、积分器和门槛仍待确定。

### DEC-017：采用 uv 统一依赖与运行

- 状态：用户已确认。来源：“采用uv组织依赖和运行程序，避免环境的配置混乱”。
- 结论：根为 uv 虚拟 workspace，两个成员各自声明依赖，共享根 .venv、uv.lock 和开发解释器选择；程序统一由 uv run --locked --package 执行，依赖变更显式更新声明与锁文件，不混用独立成员环境或手工安装。
- 初始落地（CHG-007）：根/成员 pyproject.toml、.python-version、.gitignore 已建立，离线生成两个本地成员的锁文件。后续 CHG-008 已加入 Torch/rsl-rl/TensorDict 并重新解析共享锁文件；均未执行依赖安装或功能测试。
- 解释器：开发默认使用现有 Python 3.10，元数据范围 >=3.10，不锁补丁版本；实际训练兼容能力及 CUDA 来源依 DEC-006/007 确定后可调整。
- 边界：初始成员为 package=false；CHG-009 已按用户指令切换至 uv_build、最小包入口及可编辑安装，导入检查待用户执行。共享环境不用于证明后端无隐式依赖；后端独立性仍由隔离环境中的 TST-109 验证。
- 关联：SCP-016、ARC-012、TST-210/110、CHG-007。细则见 docs/environment.md。

### DEC-018：后端版本与 JSBSim 最新正式移植基线对齐

- 状态：用户已确认。来源：“jsbsim-torch版本和jsbsim保持一致，本仓库从jsbsim最新版本开始移植”。
- 结论：以 2026-12-12 核查的最新正式版 JSBSim 1.3.3 为起点；后端发行版本为 1.3.3，上游 tag v1.3.3、提交 66f7fafc07fe13e7ede9db20873030fed2881713。核查来源及升级规则见 11-jsbsim-baseline.md。
- 边界：版本对齐不代表全部功能/API/数值兼容已实现；仍优先并行训练需要的子集，后续新增功能逐项验证。不将原生 JSBSim 加入训练后端运行依赖，也不自动跟踪 master。
- 影响：SCP-017、BKE-011、FDM-009、SCP-002；人工审阅 TST-213，未来基线对照 TST-102；jsblab 独立保持自己的版本。
- 落地：更新后端 pyproject.toml 与上游元数据、uv.lock 并同步本地可编辑安装；不运行导入检查或功能测试。变更 CHG-010。

### DEC-019：按本地 JSBGym 确定首批 C172 与任务契约

- 当前状态：经 DEC-021 调整为后续对照案例，保留下述历史来源和语义；当前不实现该机型/任务。
- 来源：用户要求沿用 JSBSim Gym 已有目标约定，并指出 thirdparty/jsbgym 已克隆可供参考。
- 落实：读取其 origin=sryu1/jsbgym、版本 0.4.3、HEAD 80adc75514ac2cf2d7120cc436a1cbfa49ba0bc8，按默认 C172 选择 c172p；先固定航迹/高度任务，再随机转向/高度任务，STANDARD 正奖励。
- 关键区别：本地实现为 11 维观测，不使用原版 Gor-Ren/gym-jsbsim 的 17 维定义；三舵面动作、固定油门/混合比、5 Hz 策略。误差实际跟踪地面航迹角，而非只比较机头 yaw。
- 追踪：APP-010、ENV-013/014、BKE-012；人工审阅 TST-214/215，未来运行 TST-111/112/102/105。完整数值和迁移差异见 12-first-aircraft-and-tasks.md。
- 边界：首批型号/目标按参考落实；预算首次扣步、terminated 语义等具体迁移约定由文档显式列出供审阅，没有运行验证或功能实现。JSBGym 仅作源码参考。

### DEC-020：本地第三方 checkout 与正式基线分开记录

- 来源：用户提供 thirdparty/jsbsim 作为参考；此前 DEC-018 已确定正式 v1.3.3 基线。
- 事实：本地 HEAD 7a99f438711842fc86231ab6e3be37e184359b73 的 CMake 标识 1.3.4.dev1；现有 v1.3.3 tag 解析为 66f7fafc07fe13e7ede9db20873030fed2881713。
- 处理：正式移植仍从已定 tag/提交读取；不切换、重置或修改用户 checkout，也不将开发 HEAD 混写为 1.3.3。thirdparty/README.md 记录两个参考来源。
- 追踪：SCP-017、BKE-011/012、TST-215/112、CHG-011。本轮只读检查，不运行第三方代码。

## 通用实施决策

### DEC-021：通用功能先行，暂不实现特定机型

- 来源：用户要求按 requirements 实现后端及模块测试，随后明确“先不要实现特定机型，先实现通用功能”，目标最终覆盖各类飞机的强化学习任务。
- 结论：当前实施通用数学/物理组件、严格表达式子集和批量运行时；机型、任务与训练适配后续接入。DEC-001/002/019 仅作案例，不固定后端维数、频率或参数。
- 实现选择：固定局部 NED/FRD、Hamilton wxyz、显式连续子系统状态和 RK4；具体支持子集/限制见第 13 号文档。这是本轮实现选择，不代表用户已验收数值结果。
- 需求与用例：SCP-020、BKE-013/014、NUM/FDM/SIM 相关子集；人工 TST-219，用户执行 TST-301～310。变更 CHG-015，无测试代跑。

### DEC-022：原生模块离线对照与显式大气配置

- 来源：用户在通用模块结果回传后要求继续下一步；在通用优先、固定 JSBSim 正式基线和用户执行验证的既有授权下推进模块原生证据。
- 实现选择：默认 ISA 保留，增加显式 jsbsim profile；从本地固定 commit 导出 C++ 源码，在独立 outputs 目录构建公共模块参考程序，离线 JSON 与 Torch 比较分离。
- 边界：C++ 工具链只用于数据生产，后端不增加原生依赖；不加载机型、不切换用户第三方 checkout，不执行原生或 Torch 测试。单位、坐标、零地球旋转/无接触/干标准条件明确记录。
- 需求与状态：第 14 号文档、BKE-015、VAL-002、TST-220/311～314、CHG-017。代码已编写，尚未编译/运行；此实施选择不等于用户已验收原生数值结果。

### DEC-023：显式命名连续组件与通用载荷组合

- 来源：用户要求继续开发通用功能模块，沿用 DEC-021 的授权与通用优先约束。
- 实现选择：为已有连续状态/RK4 添加命名布局和纯组件组合；运行时逐阶段提供当前有效质量参数，保留原三参数回调。复用既有一阶导数构建执行机构组，使用 Torch 叉积/求和实现任意作用点与固定轴物理载荷映射。
- 生命周期：Simulation 继续拥有动态历史、重置、故障与快照。组件只读同阶段输入，无隐式顺序、离散 step 或历史；布局摘要加入显式模型标识，调用者仍需标识代码和固定参数。
- 兼容边界：执行机构为连续近似，不声称原生离散 lag 全链等价；载荷矩阵仅正向映射，不实现控制分配求解。无机型、任务、训练适配或新增依赖。
- 需求与状态：BKE-016～018、第 15 号文档、TST-221/315～317、CHG-019。已编写 30 项新测试，修改后完整回归预计 94 项；均待用户运行，此实施选择不代表数值验收已通过。

### DEC-024：保留独立切片网格的三维表

- 来源：用户要求继续开发 jsbsim_torch 通用模块，沿用 DEC-021、SCP-020，不接入特定机型。
- 实现选择：扩展数值/导入层的三维表，复用 Torch searchsorted/lerp 和既有轴/二维表。保留原生每片独立网格及夹紧，再在第三轴插值；不导入时重采样。构建期打包，热路径不逐环境/全部切片循环。
- 复用及边界：共享网格沿用公共轴搜索；不同网格按真实尺寸选择。源数据复制、模型配置只读，无新增状态或依赖。XML 使用 row/column/table 及 breakPoint，至少两片；不支持四维及 lookup 别名，不扩展现有原生参考生成工具范围。
- 需求与状态：NUM-010、BKE-006/014/019、第 16 号文档、TST-222/318/319、CHG-021。新增 22 项及共享代码修改后完整回归预计 116 项，均待用户运行；这是实施选择，不代表原生数值或性能验收通过。

### DEC-025: Generic runtime/model assembly with deferred testing

- Authorization: the user requested implementation according to the backend feature list, with testing later. New scripts and execution are deferred; the user remains the eventual execution owner.
- Design: explicit counter streams, pure wind/point inflow, common-state sampled memory, fixed-axis rotor coupling, control helpers, strict SI assembly/parameters and offline initial-state ingestion.
- Ownership: Simulation owns continuous/sampled memory. ConfiguredSimulation combines writable parameters and random episodes with checkpoints. Identity binds control/state/schedule layouts. Pure RK callbacks do not mutate configuration, cursors or hidden history.
- Reuse/boundary: mature Philox core through public Torch operations, no private RNG/per-environment generator. Use matrix_exp/solve and existing tables/loads/RK4. Contract 17 specifies carrier inertia, OU/drive approximations, supported configuration and offline conversion limits; complete aircraft/training is excluded.
- Traceability: BKE-020–026, TST-223/320–328, CHG-022. New tests remain Planned and existing 116 methods need later regression. Current implementation is unverified; see implementation-status.md.

### DEC-026: Generic translating planes and compliant point contact

- Authorization: the user requested the next generic modules after the sampled-runtime rerun. This increment addresses the generic FDM-012 ground-contact layer without aircraft assets or training interfaces.
- Design: pure signed-distance queries for one translating plane per environment; fixed body-datum point loads with unilateral linear spring/damper and smooth bounded isotropic friction. Runtime callbacks use current CG and RK-stage time, with no new hidden memory or checkpoint format.
- Reuse: existing quaternion/tensor checks, point-force CG aggregation, continuous composition, strict configuration hashing and fault/reset/replay. mjlab delegates contact solving to MuJoCo/Warp and native JSBSim uses a different constraint workflow; importing those solvers would add another runtime rather than supply the required independent batched Torch force law. Record precise source/blob references in contract 19.
- Limits: explicit penalty integration requires resolved stiffness/damping/friction scales and step-size checks. Wheel/brake/rolling/static constraints, mesh collision and native equivalence remain separate. Contact NED surfaces and FlightEnvironment AGL are explicitly distinct inputs.
- Traceability: BKE-027–029, TST-225/330–332 and runner TST-329, CHG-026. Code/scripts are written, Pending user execution; manual review pending. No dependency or lock changes, tests or other project verification executed by the assistant.

### DEC-027: Fixed-distribution co-moving fuel removal and stage gross properties

- Authorization: the user explicitly requested fuel, variable-mass and dynamic-CG generic modules after the earlier CUDA/native stage completed.
- Physics: fixed body reservoir centroids and specific inertia, nonnegative removal with co-moving local momentum, capacity/unusable bounds and actual demand rates. Dry carrier plus fuel defines gross stage properties; distinguish material velocity at instantaneous CG from the derivative of CG position. Angular inertia-rate momentum flux cancels the standalone I_dot term for this explicit subset.
- Lifecycle: common-state contents/held rates; demand sampled once before each physics substep and before other sampled updates, gross properties recomputed per RK stage. Preparation/integration/finalization and all memory/clock changes share the existing row transaction. Cold reset/load/domain validation is atomic; no separate mutable fuel/mass cache.
- Reuse: existing parallel-axis aggregation, tensor/linear algebra, point flow/wrench/rotor convention, composition, strict schema/signals, fault/reset/snapshot and reporting runner. JSBSim FGTank/FGMassBalance inform bounded reservoirs and aggregation; native varying tank centroid/ground nudges/engine routing are not reproduced. mjlab per-world parameter storage is engine-specific and not an open-system fuel solver.
- Scope: explicit fixed-distribution/co-moving-removal FDM-010 subset; no slosh, in-flight refill, internal transfer/relative motion, changing within-tank geometry or nozzle momentum. No aircraft, training, new dependency or exact version restriction. Contract 21 records equations, reference blobs, APIs, schema and verification limits.
- Traceability/status: BKE-030–032, TST-227/335–338 plus shared regression TST-329/333/313/334, CHG-035. 31 methods delivered, full 245/generic 129; all new/source-revision verification Pending user execution. Earlier passes retain historical source scope. No assistant verification execution.

## 后续决策记录约定

后续每项决策记录：编号、确认日期、结论、理由、替代方案、受影响需求与验收、用户确认来源。DEC-001/002 已落实参考机型/任务，其他具体技术选型按状态继续细化；用户已确认的约束无需重复请求批准，任务源码迁移细节及其验收另行审阅。

### DEC-028 — Generic foundation followed by C172 training and inference

- Confirmed by the user. Milestone 1 delivers the necessary reusable modules
  in both packages. Milestone 2 uses C172P for the training and inference
  demonstration.
- Milestone 1 uses synthetic models and declared backend evidence for
  acceptance. Milestone 2 follows the C172P and JSBGym reference contracts.
- Traceability includes SCP-021, VAL-001–007/009–011, CHG-041, and TST-229.
  [Milestone contract](23-generic-milestone.md).
