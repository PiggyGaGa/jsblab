# 通用后端第一阶段：契约、范围与用户验证

状态：**用户已回传通用后端及连续组件共 94 项全部通过，用时 5.305 s，设备/版本未确认。** 关联 CHG-015～020、SCP-020、DEC-021。先通用基础、后机型/任务；第 12 号案例不规定当前顺序。证据见 [最新结果及原始输出](test-results/2026-12-12-generic-backend-94-tests.md)。

后续 CHG-019 在这些基础上增加命名组件、当前质量上下文、执行机构组与力系组合，契约见 [第 15 号文档](15-generic-composition.md)。新增 30 项及 Simulation 公共接口修改后的原有 64 项回归，已由用户全部运行通过（CHG-020）。

CHG-017 的显式大气配置和共享回归已有本轮用户通过证据；离线原生生成/比较仍待执行，见 [14-native-module-reference.md](14-native-module-reference.md)，不由单元测试结果替代。

CHG-021 新增三维表及 XML 导入，复用既有轴/二维插值并支持切片独立网格，详见 [第 16 号文档](16-three-dimensional-tables.md)。新 22 项和共享导出/解析修改后的完整 116 项回归待用户运行；上述历史 94 项结果仅对应 CHG-020。

## 1. 公开契约

| 项目 | 当前实现约定 |
| --- | --- |
| 单位 | 内部 SI；区分 LBS 质量与 LBF 力，绝对温度支持仿射转换。XML 表达式保留属性源单位，调用者显式转换边界。 |
| 坐标 | 固定、非旋转局部 NED；机体 FRD；位置位于质心，速度为对地速度在机体系的表达，角速度为机体相对固定导航系的角速度。 |
| 姿态 | Hamilton `[w,x,y,z]`，主动旋转 `v_ned=R(q)@v_body`；`qdot=0.5*q*[0,omega]`。欧拉角仅用于边界。 |
| 状态 | `FlightState.data=[N,13+S]`：位置 0:3、机体速度 3:6、四元数 6:10、角速度 10:13、全部连续子系统状态 13:。 |
| 质量 | 每环境质量 `[N]`、质心 `[N,3]`、完整惯量 `[N,3,3]`；分量惯量先表达于相同机体轴向，再用平行轴定理聚合。 |
| 力/力矩 | `Wrench` 含非重力机体系力 N，以及关于质心的机体系力矩 N·m。作用点/质心使用同一机体参考原点。重力独立加入，禁止重复计入。 |
| 连续模型 | `model(state,controls,time)->ModelOutput(wrench,systems_dot)`；CHG-019 另支持优先调用 `evaluate_with_mass_properties(state,controls,time,properties)`，传当前有效质量参数。时间 `[N]`，控制 `[N,A]`，每行独立；回调只读输入，无隐藏记忆、随机抽样或设备转换。新增入口和旧回调已由用户验证（CHG-020）。 |
| 积分 | eager RK4；每阶段重新计算力和所有连续子系统导数，控制保持；四元数仅在物理步末归一化。 |
| 时钟 | `dt>0`、整数 `decimation>=1`，`control_dt=dt*decimation`；默认单物理步、dt=1/60 s，可显式配置，不固定任务策略频率；每环境用 int64 已接受步数计算时间。 |
| 精度/设备 | float32、float64；创建时指定 device/dtype，运行期不隐式搬运或转换。已有用户模块通过输出，但实际设备/版本未确认，不能标记跨设备验证通过。 |
| 梯度 | 组件使用 Torch 运算；运行时 step/reset 不保留梯度图，服务训练采样，不宣称全流程可微。 |

Explicit system slices contain continuous memory and, under [contract 17](17-generic-runtime-and-models.md), sampled memory held during RK stages. Sampled scheduling, random episodes, delays and combined parameter checkpoints use that extended contract; do not hide history in callbacks. Current verification is tracked separately in [implementation-status.md](implementation-status.md).

## 2. 模块与支持范围

下表既有范围的 TST-301～309 已由用户运行通过；CHG-021 的三维扩展和修改后回归待用户运行，TST-310 尚待运行。模块通过不表示完整 JSBSim 数值等价。

| 模块 | 已编写范围 | 需求 / 用例 |
| --- | --- | --- |
| `math/units.py` | 长度、面积、质量、惯量、力、力矩、密度、压力、速度、转速、角度、功率、温度转换；未知单位/维度报错。 | NUM-001；TST-301 |
| `math/rotation.py` | 四元数组合/共轭/归一化/导数、FRD/NED、欧拉角、风轴/结构轴；退化四元数传播 NaN。 | NUM-002～004/008；TST-302 |
| `math/tables.py` | 1D 线性、2D 双线性、递增网格、单节点轴、端点夹紧；非有限查询 NaN。CHG-021 新增独立网格切片三维插值，待验证。 | NUM-010、BKE-019；TST-303/318 |
| `dynamics/mass.py`、`rigid_body.py` | 六自由度、完整惯量求解、偏心力矩、通用组件瞬时质量/质心/惯量聚合和合法性检查。 | FDM-001/002、FDM-010 属性子集；TST-304/309 |
| `dynamics/atmosphere.py` | 干标准大气、位势高度、密度/温度/压力/音速；几何高度 -500～80000 m，包线外 NaN+valid=False；地速减风得到空速及气动角，低速有标记。 | FDM-003、NUM-002/008；TST-305 |
| `models/expressions.py` | 构建时解析函数/属性、依赖排序、1D/2D 表及部分数学操作，运行期批量求值。CHG-021 新增严格三维切片导入及支持范围报告，待验证。 | FDM-008/009、BKE-006/019；TST-306/319 |
| `dynamics/controls.py` | 非对称 aerosurface_scale、一阶执行机构导数及速率限制、正分段时间 kinematic 纯函数推进。 | FDM-006 子集；TST-307 |
| `dynamics/aerodynamics.py` | 通用 CD/CY/CL 风轴力转换、机体系 Cl/Cm/Cn、参考点移矩；系数由调用者提供。 | FDM-004 子集；TST-308 |
| `dynamics/propeller.py` | 通用规定转速 CT(J)/CP(J)、推力、轴功率、负载/反扭矩、陀螺力矩、正推力诱导速度；参数由调用者提供。 | FDM-005 子集；TST-308 |
| `sim/simulation.py` | 批量 RK4、显式子系统状态、局部重置、故障隔离、纯刷新、快照、重置边界质量配置。 | NUM-005～008、SIM-001～008/011、BKE-002/003/005/013；TST-309 |
| `tools/benchmark.py` | 用户主动运行的无外力刚体吞吐、半批重置、CUDA 显存及硬件记录。 | SIM-009、VAL-004；TST-310 |

## 3. 拒绝项与未完成范围

- 表达式入口为 `<functions>`，不是完整 `<fdm_config>`。支持 `function/name`、`description`、`value`、有符号 `property`、`sum/product/difference/min/max`、`quotient/pow/atan2`、`abs/sin/cos/tan/sqrt/toradians/todegrees`、1D/2D `table`；CHG-021 扩展三维切片表（待验证），精确 XML/网格限制见第 16 号文档。未知元素/属性、不支持表维数、循环依赖、缺失属性均报错。必需输入见 `required_properties`，不把缺失属性设零。
- FunctionGraph.report() 记录源路径、SHA-256 及摘要类型、调用者提供的许可证标签、函数/输入集合和边界默认值。文件读取对原始字节求摘要；未提供许可证时明确为 None，不推断资产许可。
- 除零返回 +Inf，负数开方返回 -Inf，对应所参考 FGFunction 分支；其他非法数值保留非有限结果。min/max 保留 NaN 是显式诊断策略，不承诺原生 NaN 比较行为。
- 默认 ISA 使用 `R=287.05287`、`g=9.80665`；CHG-017 增加显式 jsbsim profile 保留原生英制节点与常数，见第 14 号文档。原生数值对照仍未执行；湿度等尚未覆盖。
- 螺旋桨覆盖正转速、正功率、前向轴流及静止静态工况，CT/CP 超表范围端点夹紧。反向轴流、风车/反推等返回无效标记和 NaN。未实现发动机、桨叶动态、桨距控制、压缩性或转速加速反作用力矩；规定转速模型不等于完整推进链路。
- 一阶执行机构要求有限正 tau/rate 与有效限位，非法参数、非有限状态/命令返回 NaN。kinematic 要求位置递增、首段时间 0、其余时间正；零时间跳变、完整 FCS XML 和离散调度未实现。kinematic.advance 为独立离散推进，不应在 RK4 回调中反复调用后冒充连续导数。
- Base mass parameters are updated only after reset with zero physics ticks. [Contract 21](21-fuel-and-variable-mass.md) adds a separate fixed-distribution co-moving fuel provider for stage gross mass, CG and inertia with explicit open-system kinematics. This does not accept complete FDM-010 or arbitrary mass transfer/slosh/exhaust behavior. Traceability: BKE-030–032, TST-227/335–338, CHG-035.
- 惯量对称性按矩阵最大元素的相对 32×dtype epsilon 检查，接受的舍入误差显式对称化；要求正定和主惯量三角不等式。组件允许半正定点质量，零质量组件不可带非零固有惯量。
- Later scope includes Earth curvature/rotation/Coriolis/global position, complete wheel/contact constraints, complete turbulence and XML/property trees, compile, multi-GPU, aircraft, tasks and RL adaptation. Contract 17 specifies the narrower sampled-system, OU-gust and generic-assembly extensions; [contract 19](19-generic-ground-contact.md) specifies compliant point contact against translating planes. These are not complete upstream implementations. Traceability: BKE-027–029, TST-225/330–332, CHG-026.

## 4. 状态、故障与复现

- Simulation 克隆初态和参数，独占状态；read_state/state_dict/refresh 返回独立数据，不隐式写文件。
- reset 的自定义状态为 `[M,13+S]`，按索引顺序对应；None 恢复构造初态。重置全部连续系统状态、时钟和故障，保留质量/重力参数，不影响其他环境。
- 故障位：1=非有限/退化积分状态，2=非有限模型输出，4=非有限控制；组合并锁存。故障行保留上一个已提交有限状态/时钟，直到 reset。结构性错误直接报错；回调不得通过跨行归约耦合环境。
- CounterRandom uses explicit stable identities, counters, streams and episodes. Gaussian wind memory belongs to sampled slices; configured checkpoints additionally preserve episode keys. Replay requires the same model/configuration/device/dtype and explicit random inputs. See contract 17 and its separate verification plan.
- 快照 v1 包含状态/连续系统、初态、质量/质心/惯量、重力、步数、故障、dt/decimation/model_id；先验证再恢复。自定义模型必须提供 model_id，调用者将其绑定模型代码及常量配置，快照不序列化回调。
- 构建/参数验证/索引重置/快照恢复有合法性检查的 CPU 同步，bool 掩码转索引也会同步。热路径不逐环境循环、解析 XML、抽取标量或向 CPU/NumPy 搬运；GPU 剖析和吞吐待测。

## 5. 新增需求

| 编号 | 优先级 | 需求 | 用例 |
| --- | --- | --- | --- |
| BKE-013 | P0 | 通用连续模型通过纯批量阶段回调提供非重力力/力矩及全部连续系统导数，所有记忆纳入权威状态，在同一积分与局部重置契约下演进。 | TST-309：耦合解析解、阶段求值、重置、快照。 |
| BKE-014 | P0 | 通用数学、质量、气动、推进、控制部件不内置机型常数，不把单机型动作/观测/时钟/参数写入后端固定契约，各子集明确限制。 | TST-301～309、人工 TST-219；后续跨构型验证。 |

## 6. 来源与复用

只读参考本地 thirdparty/jsbsim 的 **v1.3.3 / 66f7fafc07fe13e7ede9db20873030fed2881713**，通过 git show 查看：

- `src/math/FGQuaternion.cpp`：导数/方向；本实现 body→NED 主动矩阵为所参考局部→机体矩阵的转置。
- `src/math/FGTable.cpp`：1D/2D 与夹紧，改用 Torch searchsorted 和批量索引。
- `src/math/FGFunction.cpp`：运算和定义域；ElementTree 解析，Torch 运算，不复制属性管理器。
- `src/models/FGMassBalance.cpp`：平行轴和轴向，未移植 XML 惯量符号导入/完整燃油模型。
- `src/models/FGAccelerations.cpp`：刚体及地球项边界，实现零地球自转的局部形式。
- `src/models/atmosphere/FGStandardAtmosphere.cpp`：位势高度、分层和压力，仅干标准范围。
- `src/models/flight_control/FGGain.cpp`、`FGKinemat.cpp`：非对称映射与分段时间，用累积行程时间坐标向量化。
- `src/models/FGAerodynamics.cpp`：风轴符号和移矩，仅通用系数边界。

复用 Torch 线性代数/searchsorted/广播及标准库 dataclass/XML/unittest/argparse/JSON。新增代码只定义物理语义、批量连接及约束，不添加依赖，不复制机型资产或整套 C++ 类结构。通用螺旋桨按无量纲 CT/CP 定义计算，不声称移植全部 FGPropeller。

脚本、命令、资源估计、容差和输出见 [后端测试说明](../packages/jsbsim_torch/tests/README.md)。用户执行的 94 项通过证据已归档；**原生对照、隔离环境、明确设备验证和性能结果仍未提供**，助手没有重跑。
