# jsbsim_torch：后端边界与训练优先功能清单

状态：**同仓双包、训练优先、通用功能先行已确认**。用户已运行通用模块及组件回归，94 项全部通过（CHG-020）；设备/版本、原生对照及性能尚未验收，具体机型当前不实现。

关联决策：DEC-015/016。关联范围：SCP-014/015。架构入口：[09-software-architecture.md](09-software-architecture.md)。

上游基线已确定为 2026-12-12 核查的最新正式版 JSBSim 1.3.3，后端发行版本同步为 1.3.3。基线记录及 BKE-011 见 [11-jsbsim-baseline.md](11-jsbsim-baseline.md)；本表仍按首批训练需求裁剪覆盖，不代表全部 1.3.3 功能已实现。

SCP-020/DEC-021 更新顺序：先通用数学、物理组件、表达式和批量运行时，再接入模型。第 12 号文档的机型依赖盘点保留为后续案例，不再把其燃油/发动机闭包强制提升为当前通用阶段 P0。查表作为通用模型能力实施；既有一维/二维已有测试结果，CHG-021 三维扩展另待验证。

## 1. 产品与包边界

本仓库初期维护两个独立包：`jsbsim_torch` 是 PyTorch 批量飞行动力学后端，`jsblab` 是其上的无人机任务与训练环境。后端应能仅依靠自身声明的依赖独立安装并运行物理推进。当前不创建第二个仓库，不引入子模块或跨仓同步流程。

后端对外提供模型加载/构建、批量参数与状态、物理步进、派生量读取、局部状态重置和必要诊断。jsblab 负责策略动作映射、任务观测、奖励、指令、回合终止、域随机化策略与 rsl-rl 连接。

| 能力 | jsbsim_torch | jsblab |
| --- | --- | --- |
| 执行机构 | 舵机/电机等物理响应、饱和、速率及内部状态。 | 策略动作缩放、通道映射、选择控制层级；不重复物理动态。 |
| 重置 | 按 env_ids 写入物理状态、清理积分和子系统历史。 | 决定回合何时结束、初态采样，统一调度物理与 MDP 重置。 |
| 随机化 | 接受每实例参数/风等更新，保证物理有效性和依赖量刷新。 | 定义采样分布、采样时机和课程；不直接改后端内部缓存。 |
| 传感器/控制系统 | 首批物理模型确实依赖的 FCS/传感器组件及其动态。 | 策略输入的测量选择、观测噪声和历史；同一效应只在一个层级实现。 |
| 模型资产 | 描述格式、导入器、参数校验及来源元数据，最小参考模型。 | 具体任务选择机型和初态，附加训练预设与可选显示资产。 |
| 时钟 | 物理步、子系统采样及每实例物理时间。 | 控制周期、回合步数、指令和课程计时。 |

## 2. 后端需求

| 编号 | 优先级 | 需求 | 对应原需求与验证 |
| --- | --- | --- | --- |
| BKE-001 | P0 | 同仓独立包，公开接口与依赖边界允许后续单独发布；后端禁止反向依赖 jsblab。 | SCP-003/014；TST-207/109。 |
| BKE-002 | P0 | 从首个动力学实现起采用环境首维张量，CPU/GPU 共用物理语义，支持同拓扑逐实例参数。 | SIM-001～004；TST-101/103。 |
| BKE-003 | P0 | 提供批量 step、状态/参数读取与受控写入、局部 reset 和派生量刷新；刷新不推进时间或随机过程。 | SIM-004～006、FDM-008；TST-103。 |
| BKE-004 | P0 | 通用组件兼顾物理可信度与批量采样，后续机型逐项验证，不以单机型或完整 JSBSim 覆盖率约束通用阶段。 | SCP-015/020、FDM-001～009；TST-102/104/208/219/301～310。 |
| BKE-005 | P0 | 训练热路径无逐实例原生 JSBSim 调用、XML 解析或 CPU/NumPy 往返，支持数值故障按实例定位。 | SIM-003/007/008；TST-103/104。 |
| BKE-006 | P0 | 兼容范围明确到具体属性、操作符、表类型、组件及默认单位；未知项报错并保留转换记录。 | FDM-009、SCP-006；TST-102/208。 |
| BKE-007 | P0 | 功能盘点覆盖输入输出、内部状态、依赖和时序、训练用途、复用方案及验收用例；新增功能说明进入首版的必要性。 | SCP-008/011/015；TST-208。 |
| BKE-008 | P0 | 优先复用原生 JSBSim 生成离线配平/参考数据；后端运行可消费已保存结果，不强制运行时安装原生 JSBSim。 | FDM-007、SCP-002/009；TST-102/109。 |
| BKE-009 | P1 | 增量加入确有任务需求的物理模块，保留独立对照和模块诊断；不同验证等级分别声明。 | FDM-010～014；TST-108。 |
| BKE-010 | P1 | 后端独立加载、批量推进、精度/性能及依赖边界经用户验收，且接口稳定并有独立使用需求后，再评估拆仓。 | SCP-014、VAL-010；TST-109/207。 |

后端独立性不要求把全部已有功能重新实现一遍：离线初始化、配平、数据准备及成熟数学/解析工具优先复用。任何近似需声明适用包线与误差；“训练优先”不能作为静默删减首批模型必要物理效应的理由。

## 3. 功能盘点与优先级

下表为初始盘点，尚未完成逐类/逐操作符兼容审计。正式参考入口绑定 JSBSim v1.3.3 的 [FGFDMExec](https://github.com/JSBSim-Team/jsbsim/blob/v1.3.3/src/FGFDMExec.cpp)、[models](https://github.com/JSBSim-Team/jsbsim/tree/v1.3.3/src/models) 和 [XML schema](https://github.com/JSBSim-Team/jsbsim/blob/v1.3.3/JSBSim.xsd)，不要求照搬其 C++ 类层级。未来具体实现按完整基线提交溯源，不使用移动 master 的内容混入对照。

| 功能域/参考入口 | 首个并行训练闭环 | 复用方式与必要补齐 | 后续扩展 | 关联需求/用例 |
| --- | --- | --- | --- | --- |
| 坐标、刚体、传播：FGInertial / FGPropagate / FGAccelerations | P0：首批包线内六自由度、姿态和稳定积分。 | 复用成熟 Torch 数学工具；补物理方程和批量求值。 | 全球地理模型等未被首批场景使用的选项。 | NUM-001～009、FDM-001；TST-101/102。 |
| 质量：FGMassBalance | P0：质量、质心及完整惯量，支持逐实例参数。 | 参数来源可复用，必须校验单位与物理有效性。 | 燃油消耗/载荷变化，按任务需要提升优先级。 | FDM-002/010；TST-101/102/103。 |
| 大气与风：atmosphere / FGWinds | P0：首批包线内大气、重力及基础风。 | 离线参考可用原生 JSBSim；热路径需批量计算。 | 复杂湍流、特殊大气与更多环境。 | FDM-003/011；TST-102/103。 |
| 气动与辅助量：FGAerodynamics / FGAuxiliary | P0：首批机型实际用到的系数、表达式、查表和空速/迎角/侧滑等量。 | 复用模型资产，补对应 Torch 求值语义。 | 其他表达式/表结构及物理效应。 | FDM-004/009；TST-102。 |
| 推进：FGPropulsion / propulsion | P0：选定机型的推进类型、必要动态及反扭矩。 | 复用参数和参考结果；只补必要类型的批量物理执行。 | 其他发动机类型、复杂能源模型。 | FDM-005/013；TST-102/108。 |
| 飞控与执行机构：FGFCS / flight_control | P0：动作到物理输入之间必需的限幅、变化率和动态。 | 复用成熟控制/滤波组件的适用实现，补批量状态连接。 | 完整自动驾驶仪、其他 FCS/系统组件。 | FDM-006/009；TST-102/103。 |
| 地面及外力：FGGroundReactions / FGExternalReactions / FGBuoyantForces | P0：外力入口及触地判据所需真值；飞行中任务可由上层触地终止。 | 不将触地终止宣称为真实接触模型；先提供可验证力/力矩入口。 | 起落架、摩擦、浮力；首批若需起降则必要部分提升 P0。 | FDM-001/012、ENV-005；TST-102/108。 |
| 配置与属性：XML / 属性引用 / 函数与表 | P0：声明式描述、首批模型必需的 XML 和属性子集。 | 复用标准库解析；补单位/引用/操作符语义，构建时解析。 | 完整属性树、API 和脚本兼容。 | FDM-008/009、BKE-006；TST-102/208。 |
| 初始化与工具：initialization / input_output | P0：可追溯初态与配平数据、对照和诊断。 | 优先使用原生 JSBSim 离线工具及已有数据格式。 | 自研配平、线性化、通用脚本执行和外部 I/O。 | FDM-007、BKE-008；TST-102/109。 |
| 批量运行时：跨模块训练基础 | P0：批量状态、局部重置、随机流、设备驻留、故障隔离和性能计量。 | 复用 Torch，不逐实例创建 C++ 仿真器。 | 编译优化、快照/多 GPU 等按性能和应用需求推进。 | SIM-001～012；TST-103/104。 |

条件必需规则用于未来机型接入：固定翼、多旋翼、起降会改变必要子集；必须检查完整依赖并验收，不能静默忽略。当前先建立通用部件，不以任意机型必需功能反推本轮范围。新增 BKE-013/014 定义于第 13 号文档。

## 4. 功能条目模板

每个待实现功能都记录以下字段，按真实范围逐步细化，无需先穷举所有 JSBSim 类：

| 字段 | 要求 |
| --- | --- |
| 标识与来源 | BKE/FDM/SIM/NUM 编号、参考类/文件/配置及来源记录。 |
| 训练必要性 | 服务哪个首批模型/任务，属于 P0、条件必需或后续扩展。 |
| 输入与输出 | 单位、坐标、张量形状、device/dtype、作用点与时刻。 |
| 状态与依赖 | 内部动态/积分历史、参数与派生量依赖、初始化和局部重置规则。 |
| 时序 | 物理/控制/子系统频率、积分阶段求值及更新顺序。 |
| 兼容声明 | 支持的具体类型/属性/操作符、默认值、拒绝项、近似与包线。 |
| 复用评估 | 已有成熟组件、采用方式，确需新增的部分及理由。 |
| 验证关联 | TST 编号、解析/参考输入、容差与性能口径，脚本位置和用户执行结果（有证据后填写）。 |

## 5. 交付顺序与拆仓条件

1. 建立通用坐标、数值、模型回调和状态契约，不要求先指定飞机。
2. 从开始即批量实现数学、刚体、大气、质量、模型表达式、气动/推进/执行机构基础部件及局部重置。
3. 分模块交付解析/边界/耦合/批量测试和可选基准，由用户执行；在最小依赖环境验证独立性。
4. 通用基础经验证后，再选择机型、审计依赖、实现完整模型及原生参考对照；jsblab 后续接任务与 rsl-rl。
5. 依据训练需求和用户验证结果扩展物理覆盖；接口稳定且独立使用需求成立后，再评估拆仓，不把拆仓作为首版训练前置。

后端独立验收为 VAL-010 / TST-109；通用范围审阅为 TST-219，模块验证 TST-301～310。代码/脚本已编写，助手不运行测试。可靠性、吞吐和学习效果分别验收，不以奖励替代数值证据。

CHG-017 推进不依赖机型的原生模块对照，新增 BKE-015 及 TST-311～314，具体源码、数据 profile、比较条件和用户运行入口见 [14-native-module-reference.md](14-native-module-reference.md)。原生依赖仅用于离线参考，不进入后端/训练必需安装。

CHG-019 补充 BKE-016～018 的通用组件组合、执行机构组和任意作用点/固定轴载荷映射，复用已有 RK4 与显式状态。契约和组合示例见 [15-generic-composition.md](15-generic-composition.md)，模块 TST-315～317 与修改后回归已由用户运行通过（CHG-020），人工 TST-221 仍待审阅。

CHG-021 增加 BKE-019 三维查表和 XML 导入，支持不同切片网格，复用 Torch 与既有二维表，不增加依赖。见 [16-three-dimensional-tables.md](16-three-dimensional-tables.md)，TST-222/318/319 与修改后的完整回归预计 116 项，待用户审阅/运行；历史 94 项仅对应 CHG-020。

## Generic feature-list extensions

[Contract 17](17-generic-runtime-and-models.md) defines BKE-020–026: explicit random streams, wind/OU disturbance, local flow/auxiliary quantities, fixed-axis shaft dynamics, sampled control scheduling, SI model/parameter assembly, and offline initial-state consumption. Native trim solving/conversion, complete engines/system XML and aircraft-specific assets remain separate scope. Traceability: DEC-025, CHG-022 and TST-223/320–328. Track implementation and verification in [implementation-status.md](implementation-status.md); the user deferred preparation/execution of new tests.

[Contract 19](19-generic-ground-contact.md) defines BKE-027–029: batched translating planes, compliant point/skid normal loads, regularized friction, current-CG moment transfer and strict assembly. This is an explicit force-law subset of FDM-012, with wheel/static-constraint/native-equivalence acceptance separate. Traceability: DEC-026, CHG-026, TST-225/330–332. Current status is in the dedicated ledger.

[Contract 21](21-fuel-and-variable-mass.md) defines BKE-030–032: bounded reservoirs, dry-plus-fuel mass/CG/inertia, co-moving-removal kinematics/momentum and common-state runtime/assembly. This FDM-010 subset excludes arbitrary internal mass motion and exhaust-relative flow. Traceability: DEC-027, CHG-035, TST-227/335–338. Status remains in the dedicated ledger.
