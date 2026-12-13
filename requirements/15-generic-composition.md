# 通用连续组件、执行机构组与力系组合

Extension: [contract 17](17-generic-runtime-and-models.md) adds sampled components in the same state layout, explicit random episodes and combined parameter checkpoints. Its timing/ownership rules extend this CHG-019 continuous-component contract. Verification belongs in [implementation-status.md](implementation-status.md); TST-223/320–328 cover the extension plan.

状态：**用户已运行新增 30 项及原有 64 项回归，94 项全部通过，用时 5.305 s（CHG-020）。** 包含 CHG-019 仿真阶段回调分发修改后的验证，设备/版本未确认。证据见 [完整结果与原始输出](test-results/2026-12-12-generic-backend-94-tests.md)。助手没有重跑，也没有增加依赖。关联 DEC-023、TST-221/315～317；人工审阅与原生对照仍单独验收。

## 1. 需求与复用边界

| 需求 | 层级与优先级 | 契约与验收 |
| --- | --- | --- |
| BKE-016 | L2，P0 | 命名连续状态布局与纯组件组合；各组件读取同一 RK 阶段状态和当前有效质量参数，只返回自己的导数与可选力系。局部重置、故障隔离和快照继续由 Simulation 管理。TST-315。 |
| BKE-017 | L1，P0 | 任意数量作用点的批量合力/关于 CG 的合矩；支持每环境不同固定方向与几何的推力阵列、独立轴向自由矩及正向分配矩阵。SI/FRD，禁止隐含机型和动力装置假设。TST-317。 |
| BKE-018 | L1，P0 | 复用现有一阶导数，构建显式状态、参数构建期校验的执行机构组；参数按环境/通道配置，命令和速率限幅、非有限诊断、解析阶跃与局部重置。TST-316。 |

依赖已有 BKE-013/014、NUM-002/005～008、FDM-001/005/006/008 相关子集、SIM-001～005/007/011；仍遵守 SCP-008～011/020。这是多种机型后续共用的组装基础，不要求指定飞机、动作维数或策略频率。它没有实现完整 FCS、发动机、机型导入、任务或训练接口。

复用 Python 标准库 dataclass/MappingProxyType/hashlib、Torch 张量/叉积和既有 first_order_derivative、FlightState、Wrench、RK4、reset、snapshot。新增代码仅补充命名状态映射、组件契约、批量几何与参数检查；不另写积分器、通用计算图、调度器或控制分配求解器。需要无约束线性求解时使用成熟 Torch 公共接口；约束、秩亏和执行机构可行性需上层自行定义。

## 2. 连续状态与阶段求值

实现位于 `sim/composition.py`，从 `jsbsim_torch.sim` 导出。

| 接口 | 语义 |
| --- | --- |
| StateLayout | 有序 `(name,width)` 布局，名称唯一，宽度为非负整数；只映射 FlightState.systems `[N,S]`，不保有第二份状态。零宽度用于纯力系组件。 |
| layout.new_state / view | 初始化统一 `[N,13+S]` 状态；view 返回视图，可在交给 Simulation 前设置初态，组件求值期间只读。 |
| ContinuousComponent | 声明名称、连续状态宽度及纯求值函数；无隐藏历史、运行期注册或离散更新周期。 |
| StageContext | 读取该阶段 state、controls `[N,A]`、time `[N]`、local_state，以及 system(name) 命名视图。mass_properties 是本次阶段的运行时有效参数。 |
| ComponentOutput | derivative 必须严格 `[N,本组件宽度]`；仅零宽度允许 None。wrench 可为 None，表示明确无机械载荷。各组件 Wrench 都应在体轴、关于当前 CG，组合器直接求和。 |
| CompositeDynamics | 聚合导数与力系，校验形状/device/dtype，保留非有限值供运行时隔离；只遍历固定组件，不遍历环境。空列表返回零力系和零宽度导数。 |

组件读取相同阶段状态，不能依赖列表中前一个组件刚返回的导数或输出；耦合量从命名状态或纯函数计算。不得修改上下文及质量张量、抽样、累积历史或调用带副作用的离散 step。只读是接口契约，并非 Tensor 写保护；为避免每阶段复制大批量数据，没有逐组件复制输入。离散控制器/延迟、随机风与调度后续单独定义。

Simulation 支持可选 `evaluate_with_mass_properties(state,controls,time,properties)`，存在时优先调用，原三参数回调继续可用。CompositeDynamics 使用此入口获取每阶段有效质量与 CG；configure_mass 或 load_state_dict 后不会引用闭包中旧参数。直接调用组合模型时，如组件需要质量参数，应显式传 `mass_properties=...` 或调用上述入口，缺失时报错。

构建 Simulation 时必须传 `model_id=model.model_id`。组合模型标识追加有序名称/宽度的 SHA-256，防止同总宽度但状态顺序不同的快照恢复。调用者提供的基础标识仍须识别模型代码和固定参数；布局摘要不识别回调实现或执行机构参数变化。快照沿用 v1，包含连续状态与运行时质量，不序列化函数、静态几何、执行机构配置；恢复前需重建匹配模型。当前没有固定参数在线修改/随机化接口。

## 3. 执行机构组

`jsbsim_torch.dynamics.FirstOrderActuatorBank` 接收相同 device/dtype 的有限 `[N,A]` time_constant、lower、upper、rate_limit，要求 N/A 正数、tau/rate 正数、lower<=upper。构建时复制参数，之后原输入修改不改变实例；动态 position 始终由调用者/Simulation 持有。

derivative(position,command) 复用既有一阶 ODE：先夹紧目标命令，再按 `(target-position)/tau` 求导并限速。位置、命令和上下限为同一物理单位，例如 rad 或 N，tau 为 s，rate 为对应单位/s。无隐式策略动作缩放。非有限状态/命令保留 NaN 诊断；组合运行时按环境隔离。

这是连续一阶近似，不声称复现 FGActuator 的离散双线性滤波和完整 lag/deadband/hysteresis/bias/delay/failure 链。RK4 有步长稳定性要求；导数限幅和目标限幅不保证任意步长下积分状态硬限幅。选用能解析最快时间常数的步长，当前不静默投影状态。

## 4. 任意作用点与固定推力方向

`jsbsim_torch.dynamics.sum_point_forces` 输入 force_body/points_body `[N,K,3]`、cg_body `[N,3]`、可选 free_moments_body `[N,K,3]`；K>=1，float32/float64。所有位置为同一体轴 FRD 基准点的米，力为 N，自由矩为 N·m；输出：

`F = sum(F_i)`，`M_CG = sum((point_i-CG) × F_i + free_moment_i)`。

自由矩不含作用点到 CG 的移矩。已经关于 CG 的 Wrench 应直接交给组合器，不能再次移矩。函数不裁剪或掩盖非有限值。可用它处理逐阶段变化的方向/位置。

ThrustArray 构建时接收有限 `[N,K,3]` 单位轴和作用点，容许 64 eps 级单位长度舍入误差并归一化，复制保存静态几何。evaluate 接收 `[N,K]` 实际推力和可选独立轴向自由矩，方向分别按给定轴及右手规则。允许代数有符号推力，物理可逆性和工作包线由推进模型限定；不自动推断转向、反扭矩、功率、陀螺矩或电机动态。

allocation_matrix(cg_body,torque_per_thrust=None) 返回 `[N,6,K]`，行顺序 Fx/Fy/Fz/Mx/My/Mz。可选有符号轴向力矩/推力增益为 `[N,K]`、单位 m，仅为调用者给定的线性近似。矩阵为物理载荷正向映射，不包含动作归一化、逆分配、约束求解或可控性保证；CG 更新后重新计算。

## 5. 最小组合示例（待用户运行）

以下仅为两个抽象施力元件的组合示意，不是机型或训练入口；参数不作为项目默认值。

```python
import torch
from jsbsim_torch import MassProperties, Simulation, SimulationConfig
from jsbsim_torch.dynamics import FirstOrderActuatorBank, ThrustArray
from jsbsim_torch.sim import ComponentOutput, CompositeDynamics, ContinuousComponent

n, k = 4, 2
tau = torch.full((n, k), 0.2)
bank = FirstOrderActuatorBank(
    tau, torch.zeros_like(tau), torch.full_like(tau, 10.0), torch.full_like(tau, 50.0)
)
axes = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]]).expand(n, k, 3)
points = torch.tensor([[[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]]).expand(n, k, 3)
loads = ThrustArray(axes, points)

model = CompositeDynamics(
    [
        ContinuousComponent(
            "force_state",
            k,
            lambda c: ComponentOutput(
                derivative=bank.derivative(c.local_state, c.controls)
            ),
        ),
        ContinuousComponent(
            "loads",
            0,
            lambda c: ComponentOutput(
                wrench=loads.evaluate(
                    c.system("force_state"), c.mass_properties.cg_body
                )
            ),
        ),
    ],
    model_id="abstract-force-example-v1",
)
initial = model.layout.new_state(n)
properties = MassProperties(
    torch.ones(n), torch.zeros(n, 3), torch.eye(3).expand(n, 3, 3)
)
sim = Simulation(
    initial,
    properties,
    model=model,
    model_id=model.model_id,
    config=SimulationConfig(dt=0.005, decimation=4),
    gravity_ned=torch.zeros(n, 3),
)
sim.step(torch.ones(n, k))  # N；与状态及参数使用同一 device/dtype
state = sim.read_state()  # 调用者拥有的副本
```

## 6. 参考来源与差异

本轮静态读取 `thirdparty/jsbsim` 的 v1.3.3（完整提交 `66f7fafc07fe13e7ede9db20873030fed2881713`），未切换 checkout：

- `src/models/propulsion/FGForce.cpp`：体轴载荷变换、自由矩和力臂叉积。本接口直接接收 FRD/SI，不混入上游结构坐标及英寸单位。
- `src/models/FGAircraft.cpp`：聚合多个物理模块的力/力矩；本实现额外将连续记忆统一交给批量 RK4。
- `src/models/flight_control/FGActuator.cpp`：原生离散 lag/历史及后续控制链；仅用于明确当前连续近似的兼容边界，没有照搬单实例有状态实现。

架构沿用 ARC-002/003/008 与既有 mjlab 参考所得的数据归属规则；本轮没有新增 mjlab API 依赖。上述源码阅读不是原生数值对照证据。

## 7. 用户验收

| 用例 | 文件 | 验证范围与状态 |
| --- | --- | --- |
| TST-221 | 本文及接口人工审阅 | 需求映射、只读契约、参数生命周期、布局标识、单位、复用和近似范围；待用户审阅。 |
| TST-315 | `tests/test_composition.py`，13 项 | 命名布局、空/零宽度、力系聚合、闭式耦合解、float32、声明顺序与快照身份、错误契约、行故障/局部重置、快照重放、质量/CG 更新及恢复。用户运行通过，CHG-020。 |
| TST-316 | `tests/test_actuator_bank.py`，7 项 | 异构参数、限幅/恢复、参数所有权、非有限/非法输入、解析阶跃与局部重置。用户运行通过，CHG-020。 |
| TST-317 | `tests/test_effectors.py`，10 项 | 手算力/矩、CG 移矩、纯力偶、任意轴/两种精度、批次差异、分配矩阵、几何所有权及非有限传播。用户运行通过，CHG-020。 |

各模块命令、资源、容差及输出说明见 [测试 README](../packages/jsbsim_torch/tests/README.md)。用户已用以下完整套件命令验证公共导出与 Simulation 回调修改：

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

本轮实际汇总为 94 项 / 5.305 s / OK，设备与内存未提供。小批次 CPU 原资源估计为数秒至数分钟、进程内存约 1 GB 以内，不据此认定实际设备或资源达标。默认终端输出，可保存到 `outputs/backend-tests`。新解析积分用例 float64 绝对容差 2e-9，float32 为 3e-6；几何代数通常 1e-10，任意轴 float32 为 2e-6，详细设置见脚本。无需原生构建或飞机文件；原生 TST-312/313、性能和设备覆盖继续单独验收。
