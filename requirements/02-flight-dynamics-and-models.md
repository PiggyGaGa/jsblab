# L1：飞行动力学与模型

依赖：L0。输出：可批量求值的力、力矩、状态导数、子系统状态及诊断量，不依赖任务奖励或训练器。

包归属：`jsbsim_torch`。当前先实现并行训练通用组件，暂不实现特定机型；未来接入机型时再检查其完整物理依赖闭包，避免忽略必要能力。盘点见 [10-jsbsim-torch.md](10-jsbsim-torch.md)，当前实现子集见 [13-generic-backend.md](13-generic-backend.md)；原生离线工具优先复用。

正式移植基线为 JSBSim 1.3.3，上游 tag 与完整提交见 [11-jsbsim-baseline.md](11-jsbsim-baseline.md)。后端发行版本与该基线一致，具体支持范围仍逐项验收。

## 核心需求

| 编号 | 优先级 | 需求 | 验收依据 |
| --- | --- | --- | --- |
| FDM-001 | P0 | 支持六自由度刚体平动与转动，统一汇总力、力矩和作用点。 | 解析算例以及逐模块、单步、短轨迹对照通过。 |
| FDM-002 | P0 | 支持质量、质心及完整惯量张量，明确模型参考点和质心变化的处理。 | 偏心力矩、非对角惯量、非法惯量检查正确。 |
| FDM-003 | P0 | 提供可配置重力、大气密度、压力、温度及风场；首版适用高度/速度范围明确。 | 对照参考模型；无风、定常风及包线边界可复现。 |
| FDM-004 | P0 | 支持首批模型所需的气动力和力矩表达，包括空速、迎角、侧滑角、角速度和操纵量影响。 | 相同输入下系数、力和力矩逐项对照，定义低空速行为。 |
| FDM-005 | P0 | 支持首批模型所需的推进链路，区分控制指令、推进状态、推力及反扭矩。 | 稳态扫描、阶跃响应、推力方向及能量/功率关系验证。 |
| FDM-006 | P0 | 支持动作限幅、变化率限制及首批执行机构动态。 | 饱和、反向、延迟/滞后响应对照，状态可独立重置。 |
| FDM-007 | P0 | 明确初始化、配平状态来源和子系统初始状态；配平过程独立于热路径。 | 固定翼初始状态无未解释的瞬态；保存的配平结果可追溯。 |
| FDM-008 | P0 | 建立声明式模型配置及验证规则，支持同拓扑模型的每环境参数变化。 | 换参数无需修改任务代码；错误参数在运行前定位。 |
| FDM-009 | P0 | 声明支持的 JSBSim XML、属性、表达式、查表及系统组件子集。 | 兼容清单与测试模型关联，未知/不支持项明确报错。 |
| FDM-010 | P1 | 支持随燃料消耗/载荷改变的质量、质心及惯量，并明确方程适用条件。 | 质量变化、力矩及耗油时序对照。 |
| FDM-011 | P1 | 增加阵风/湍流、传感器相关环境扰动以及地效等模型。 | 每个模型有参数、参考依据、包线和独立验证。 |
| FDM-012 | P1 | 支持地面反力、起落架及接触相关动力学，用于起降任务。 | 接触稳定性、步长敏感性、反弹/摩擦和参考场景验证。 |
| FDM-013 | P1 | 扩展多旋翼旋翼作用、布局、混控及机体阻力，区分参考兼容和新增模型。 | 悬停平衡、差动控制方向、转速动态和机型参数验证。 |
| FDM-014 | P2 | 扩展 VTOL 过渡、复杂推进和其他 JSBSim 子系统。 | 增量兼容清单及对应飞行包线验证。 |

The original generic CPU passes do not accept this complete table or establish native equivalence. Aircraft-specific dependencies remain deferred. CHG-035 adds the explicit FDM-010 fixed-distribution/co-moving fuel-removal subset in [contract 21](21-fuel-and-variable-mass.md): BKE-030–032, TST-227/335–338. Actual execution status is in the separate implementation ledger; slosh, within-tank centroid motion, arbitrary internal transfer and exhaust-relative momentum remain later scope.

CHG-021 扩展通用三维系数表和函数 XML 导入，保留不同切片各自的网格/边界，不依赖特定机型。对应 NUM-010、FDM-008/009、BKE-019、TST-222/318/319，契约见 [第 16 号文档](16-three-dimensional-tables.md)。新测试及共享解析器修改后回归待用户运行。

[Contract 17](17-generic-runtime-and-models.md) specifies the generic wind/OU, point-flow, dynamic shaft, control, model assembly and offline initialization subsets. BKE-020–026 and TST-223/320–328 refine the applicable FDM requirements without claiming complete native equivalence. Implementation/verification is recorded in [implementation-status.md](implementation-status.md); new test work is deferred by user instruction.

## JSBSim 功能覆盖规划

此表是待落实的覆盖计划，**不是已支持功能清单**。每个类别实施前还需细化到具体类型、操作符、属性和参考文件。

| 功能类别 | 首个闭环建议范围 | 后续扩展或待确认 |
| --- | --- | --- |
| 状态传播 | 明确地理假设下的六自由度传播 | 全球坐标、旋转地球及全部传播配置 |
| 质量与惯量 | 固定质量、质心、完整惯量 | 油箱、载荷与时变质量 |
| 气动 | 首批机型实际引用的函数和查表 | 其他函数、表结构及高阶效应 |
| 推进 | 首批机型需要的发动机/螺旋桨或电机/旋翼类型 | 涡轮、喷气、火箭等其他类型 |
| 控制与系统 | 首批配置需要的增益、限幅、滤波和执行机构 | 更完整的 FCS/系统组件与调度语义 |
| 环境 | 首版包线内大气、重力和基础风 | 湍流、地形和更复杂环境 |
| 接触与外力 | 外部力/力矩入口；飞行中任务可用触地终止 | 真实地面反力、接触及浮力 |
| 配置与属性 | 首批模型用到的 XML 子集和属性映射 | 完整属性树、脚本和 API 兼容 |
| 初始化与配平 | 对照来源明确的初值/离线配平 | 更多配平模式和批量配平求解 |

对照模式应保持与参考版本一致的模型输入、更新顺序、积分设置和单位。训练优化模式若改变积分器、模型或近似，应单独标识其误差，不能继续标记为同等级兼容。

## 导入与模型资产

导入可在 CPU 上解析 XML，并转换为运行时配置/张量；每步不重新解析 XML。对默认单位、相对文件路径、外部模型依赖、属性读写和有状态组件的调度需明确规则。不得把未知字段默认为零或静默忽略。

导入报告至少包含：源文件及哈希、JSBSim 版本、模型许可证、采用的默认值、支持项、拒绝项、手工转换步骤和允许包线。新增无人机参数必须有来源与标定说明。

## 技术依据

[JSBSim XML schema](https://github.com/JSBSim-Team/jsbsim/blob/master/JSBSim.xsd)列出了质量、气动、推进、地面反力、控制系统等配置域；[官方文档入口](https://jsbsim.sourceforge.net/documentation.html)提示手册与源码可能存在时间差，因此需同时冻结参考源码与配置。
