# 软件框架与整体架构草案

CHG-060: The current implementation uses the user's copied mjlab source,
retaining typed configuration, task registration, managers and runner workflows.
Only flight/backend connections are adapted. [Contract 25](25-copied-mjlab-flight-adaptation.md)
is the current binding and acceptance reference (SCP-008/012/023,
TST-233/359–363). Older design and port notes below remain historical context.

The initial environment port uses `thirdparty/mjlab`. Its effective contract
and exact copy provenance are recorded in [contract 22](22-jsblab-environment.md).
The source paths below describe the earlier architecture review.

状态：**待用户审阅，未开始代码实现**。本轮只阅读参考源码并整理设计，没有运行测试、仿真或训练。本文类名、目录和接口均为提案。

已确认范围更新（CHG-004/014 / DEC-014）：原生 PyTorch 批量环境通过薄适配层接入 rsl-rl。以下架构按此范围修订；其他架构提案仍待审阅。

已确认结构与优先级更新（CHG-005 / DEC-015/016）：同仓维护独立后端包 jsbsim_torch 和上层包 jsblab，后端功能优先服务并行训练；接口稳定且独立验收后再评估拆仓。具体数值、机型和接口细节仍待评审，未开始功能实现。

已确认环境更新（CHG-007 / DEC-017）：统一使用 uv workspace。CHG-009 已进一步启用成员 uv_build 构建与可编辑安装，根仍是虚拟 workspace；导入检查待用户执行，无物理或训练测试结果。

## 1. 总体方案

建议采用 mjlab 的“仿真层 + manager 任务层 + 训练适配层”组织方式，将其 MuJoCo Warp 后端对应为 PyTorch 批量飞行动力学。保持用户通过配置组装机型和任务的体验，将自研范围集中在成熟组件尚不能满足的飞行动力学张量计算及连接部分。

核心组合关系为：**模型资产 → 飞行器描述 → 批量仿真 → 任务环境 → 框架适配 → 训练/评估**。其中 Scene 负责组织场景对象，Simulation 是物理状态和推进的唯一所有者，Environment 负责控制周期与回合生命周期，rsl-rl 负责学习算法。

模型描述、动力学和 Simulation 归属 `jsbsim_torch`；Scene/Entity、MDP 和 rsl-rl wrapper 归属 `jsblab`。`jsblab → jsbsim_torch → PyTorch` 为单向依赖，训练侧另外依赖 rsl-rl。后端独立安装和运行时无需 jsblab、rsl-rl 或 viewer；相关能力清单见 [后端专项需求](10-jsbsim-torch.md)。

移植起点已按 DEC-018 / CHG-010 对齐至 JSBSim 1.3.3，后端发行版本同为 1.3.3；源码 tag/提交与升级规则见 [基线记录](11-jsbsim-baseline.md)。该版本号不改变训练优先的功能范围，也不表示尚未完成的功能已经兼容。

```mermaid
flowchart TD
    subgraph Backend[jsbsim_torch：独立批量后端]
        Assets[机型配置 / JSBSim XML] --> Model[模型导入与 AircraftSpec]
        Model --> Sim[Simulation：PyTorch 批量动力学]
    end
    subgraph Lab[jsblab：任务与训练环境]
        Task[任务配置 / MDP terms] --> Env[ManagerBasedRlEnv]
        Scene[Scene：飞行器与传感器视图] --> Env
        Env --> Adapters[rsl-rl 薄适配]
    end
    Sim --> Scene
    Sim --> Env
    Adapters --> Workflow[训练 / 评估 / 回放 / 导出]
```

图中为组装和数据关系。代码依赖保持上层引用下层；Simulation 不导入 manager、Environment、训练器或 viewer。manager 使用 Environment 提供的上下文，但不互相隐式修改状态。

## 2. mjlab 参考与取舍

参考对象是本地 `../mjlab` 工作区，读取时 HEAD 为 `48d65491cc3de3a7cfa9963dcf8458e23798c1f5`。本地可能含项目定制；该提交用于定位参考背景，不是 jsblab 依赖版本，也不表示所读文件均与 HEAD 完全一致。以下只描述已阅读的本地结构。

| mjlab 参考位置 | 观察到的结构 | jsblab 建议 |
| --- | --- | --- |
| [architecture_overview.rst](../../mjlab/docs/source/architecture_overview.rst) | 仿真层与 manager 层分离，配置组合任务。 | 采用相同分层思路与生命周期。 |
| [manager_based_rl_env.py](../../mjlab/src/mjlab/envs/manager_based_rl_env.py) | 用 decimation 组织物理子步，调度 manager、重置与观测。 | 保留编排方式；按飞行动力学明确派生量刷新、末态保存和指令更新。 |
| [scene.py](../../mjlab/src/mjlab/scene/scene.py)、[entity.py](../../mjlab/src/mjlab/entity/entity.py) | Scene 组合实体、传感器及模型描述，Entity 绑定后端数据。 | Scene 保留对象访问作用，首版每环境一架飞行器，Entity 作为状态视图。 |
| [sim.py](../../mjlab/src/mjlab/sim/sim.py)、[sim_data.py](../../mjlab/src/mjlab/sim/sim_data.py) | 模型/运行数据分离，Warp 执行及 Torch 桥接。 | 保留模型/状态分离；直接持有 Torch 张量，无需 Warp 桥接。 |
| [manager_base.py](../../mjlab/src/mjlab/managers/manager_base.py)、[reward_manager.py](../../mjlab/src/mjlab/managers/reward_manager.py) | 函数或有状态类作为 term，由 manager 聚合并局部重置。 | 优先评估复用通用聚合与生命周期逻辑；任务项改为飞行领域内容。 |
| [scene_entity_config.py](../../mjlab/src/mjlab/managers/scene_entity_config.py)、[event_manager.py](../../mjlab/src/mjlab/managers/event_manager.py) | 实体解析包含关节/几何索引，事件包含模型字段重算。 | 不能直接假设后端独立；适配为舵面、发动机、旋翼名称及飞行参数刷新。 |
| [registry.py](../../mjlab/src/mjlab/tasks/registry.py)、[velocity_env_cfg.py](../../mjlab/src/mjlab/tasks/velocity/velocity_env_cfg.py) | 注册任务，区分训练/回放配置，用工厂组合任务项。 | 借鉴小型注册表和配置工厂，机型与任务分开，避免重复配置。 |
| [vecenv_wrapper.py](../../mjlab/src/mjlab/rl/vecenv_wrapper.py)、[runner.py](../../mjlab/src/mjlab/rl/runner.py) | wrapper 处理观测和 done，runner 扩展保存/导出。 | 先复用 rsl-rl runner 公共能力；只补必要 wrapper，不默认复制 runner。 |
| [train.py](../../mjlab/src/mjlab/scripts/train.py)、[pyproject.toml](../../mjlab/pyproject.toml) | CLI 将任务、环境、runner 组装；本地含渲染和定制后端依赖。 | 保留入口职责，按功能分组依赖，不照搬本地完整依赖集。 |

这些引用是阅读定位；运行 jsblab 时不要求存在相邻 mjlab 仓库。源码复用前仍需核查具体文件许可及依赖闭包，保留必要来源声明。

## 3. 包结构与职责

同仓双包及 uv_build 已建立；CHG-015 交付通用物理/运行时，CHG-016 已记录用户运行 51 项模块测试全部通过。契约/限制见 [13-generic-backend.md](13-generic-backend.md)，其余上层仍为规划。目录见 [docs/README.md](../docs/README.md)。

```text
jsblab/
├── requirements/                   需求、架构、用例和变更记录
├── docs/                           目录指南及未来使用/开发说明
├── pyproject.toml                  uv workspace 虚拟根
├── uv.lock                         共享锁文件
├── .python-version                 开发解释器选择
├── packages/
│   ├── jsbsim_torch/
│   │   ├── pyproject.toml          后端成员元数据与 uv_build
│   │   ├── src/jsbsim_torch/
│   │   │   ├── __init__.py          最小包入口，仅含说明
│   │   │   ├── math/               单位、坐标及成熟数学工具的薄封装
│   │   │   ├── models/             规范化模型描述、校验与 JSBSim 导入
│   │   │   ├── dynamics/           环境、质量、气动、推进、执行机构及刚体方程
│   │   │   ├── sim/                批量状态/参数、积分、推进与局部重置
│   │   │   └── assets/             Standalone JSBSim XML snapshot
│   │   ├── tests/                  未来后端测试；用户执行
│   │   └── tools/                  未来离线对照、数据准备及性能脚本
│   └── jsblab/
│       ├── pyproject.toml          训练成员元数据与 uv_build
│       ├── src/jsblab/
│       │   ├── __init__.py          最小包入口，仅含说明
│       │   ├── entity/             AircraftEntity 与后端状态视图
│       │   ├── scene/              飞行器与任务传感器组合
│       │   ├── sensor/             策略测量、噪声、偏置、采样与延迟
│       │   ├── managers/           manager/term 聚合与生命周期
│       │   ├── envs/               环境编排及通用飞行 MDP terms
│       │   ├── tasks/              任务注册、配置与机型覆盖
│       │   ├── rl/                 rsl-rl wrapper 与必要配置连接
│       │   ├── asset_zoo/          Aircraft catalog, XML assets, and configuration
│       │   ├── scripts/            train/evaluate/play/export 入口
│       │   └── utils/              少量通用辅助
│       └── tests/                  未来环境与适配测试；用户执行
└── tests/integration/              未来跨包验证；用户执行
```

Both members declare their direct dependencies and use the shared uv
workspace. jsblab references the local backend through `workspace = true`.
The application supplies its aircraft catalog and asset root to the backend.
The backend also contains the matching XML snapshot for standalone loading.
[Aircraft asset ownership](23-generic-milestone.md#aircraft-asset-ownership).

| 模块 | 负责 | 边界 | 对应需求 |
| --- | --- | --- | --- |
| jsbsim_torch.math | 物理单位和坐标约定，封装已有批量数学函数。 | 不实现通用数学库。 | NUM-001～010、SCP-008 |
| jsblab.asset_zoo | Own the built-in aircraft catalog, XML assets, and model configuration. | Tasks select the aircraft and pass its entry point and asset root. | FDM-007–009, SCP-007, ARC-011 |
| jsbsim_torch.models | Parse and validate the supplied model data and assemble its physical components. | Construction resolves references and prepares the tensors consumed during stepping. | FDM-007–009, SCP-014, ARC-011 |
| jsbsim_torch.dynamics | 根据当前状态和参数计算导数、力/力矩、子系统响应。 | 不读奖励或回合状态；不自行重置、不拥有全局随机状态。 | FDM-001～014 |
| jsbsim_torch.sim | 调度物理子模型与积分，拥有状态、工作缓冲、物理时钟和随机过程状态。 | 不定义任务成功条件、策略动作含义或 rsl-rl 数据类型。 | SIM-001～011 |
| entity + scene | 提供飞行器名称、组件索引、状态视图及组合配置。 | 不复制物理状态，不按视觉需求改变物理地理原点。 | SCP-003、SIM-004、APP-005 |
| sensor | 从真值构造测量，管理采样/延迟状态。 | 传感器误差与物理风场分开；不通过观测噪声伪装动力学扰动。 | ENV-003/010 |
| managers + envs | 组合 MDP terms，控制周期、回合、终止和局部重置。 | 不重新实现气动力、推进或积分。 | ENV-001～012 |
| tasks | 将机型、指令、动作、奖励与训练预设组成具体任务。 | 不把固定翼/多旋翼分支散落到通用环境。 | APP-001～008 |
| rl | 翻译 rsl-rl 数据契约，处理框架要求的启动/终止语义。 | 不包含 PPO 优化、网络层、rollout storage 的重复实现。 | RL-001～012 |
| scripts | 读取配置、组装对象、调用成熟训练器/导出器。 | 不包含另一个训练循环或物理实现。 | RL-006～009 |

首版 Scene 每个环境只管理一架同拓扑飞行器和环境/传感器。多架交互、碰撞场景及复杂地形不因采用 Scene 命名而自动纳入首版。不同批次相互独立，无需为防碰撞把环境在物理空间平移；并排回放可使用独立显示偏移。

上表 entity/scene、sensor、managers/envs、tasks、rl 和训练 scripts 均在 jsblab。若首批物理配置依赖特定传感器/FCS 模型，其必要物理状态留在后端，并向任务侧暴露结果；不与上层噪声/延迟重复建模。

## 4. 模型构建与物理数据

### 4.1 构建链路

后端负责：资产配置或支持的 JSBSim XML → `AircraftSpec` → 单位/引用/支持项校验 → `FlightModel` 与组件索引 → 批量参数和运行状态分配 → `Simulation`。jsblab 随后通过后端公开接口绑定 Scene/Entity 视图，不能访问私有缓存或另外建立物理状态。

`AircraftSpec` 是机型的规范化描述，不是新语言或通用编译器。XML 解析优先复用标准库；只补 JSBSim 语义转换。表达式、属性引用及查表仅处理已声明子集，构建时解析到可批量求值的配置/算子，未知项明确拒绝。物理子模型的依赖与更新顺序构建时确定。

这里的“构建模型”不等于调用 `torch.compile`，首版 eager 路径应独立成立。编译优化后续按性能证据引入。

### 4.2 数据所有权提案

| 数据对象 | 内容 | 所有者与读写规则 |
| --- | --- | --- |
| AircraftSpec / FlightModel | 机型描述、固定拓扑、组件名、默认参数及求值配置。 | 构建后作为只读基准；不被一次随机化改写。 |
| Simulation.parameters | 批量有效质量/惯量、系数、执行机构参数等。 | Simulation 分配；域随机化经显式更新入口写入，并刷新依赖量。 |
| Simulation.state | 位姿、速度、角速度、推进/执行机构/风等动态状态，积分历史与物理时间。 | 由 Simulation 更新；外部初始化/重置通过写入方法。 |
| Simulation.derived | 空速、迎角、侧滑角、大气量、力/力矩等当前状态派生量。 | 按当前状态与参数刷新；字段声明所属参考系、单位和有效时刻。 |
| AircraftEntity.data | 上述状态和派生量的视图及命名访问。 | 不拥有第二份物理状态；只读访问和受控写入分开。 |
| Sensor state / measurements | 偏置、采样时刻、延迟队列和最近测量。 | sensor 模块拥有，统一受 Environment 调度；测量与真值分开。 |
| MDP state | 指令、动作历史、观测历史、奖励累计、课程和回合计数。 | 对应 manager 或 Environment 拥有；按 env_ids 重置。 |
| Transition snapshot | 转移末态观测、标志和结束原因，以及交付算法所需的稳定数据。 | Environment/适配器负责生命周期，写入 rollout 前不能被原地覆盖。 |

张量首维为 `N`。共享物理参数可保留 `[1, ...]` 并广播；需要逐环境随机化的字段在构建/初始化时分配 `[N, ...]`，不得向广播视图原地写入。热路径不根据回合随机改变张量拓扑。

建议状态字段显式区分 `position_n`、`velocity_n`、`angular_velocity_b` 和带方向含义的姿态名称。`n` 为选定导航系，`b` 为机体系；具体四元数顺序与局部/全球模型仍由 DEC-004/005 确认，不把暂定约定伪装成既定接口。

### 4.3 物理子模型与积分

每个物理步由 Simulation 按冻结的数值方案调度：输入保持与执行机构/推进动态 → 所需环境与质量状态 → 气动/推进/外力汇总 → 刚体及子系统导数 → 积分 → 刷新下一状态的派生量。这是依赖关系说明，不要求每个模块简单顺序更新一次。

若选择多阶段积分器，相关连续子系统必须在正确阶段状态上求值，不能先推进子系统一次再伪称全系统高阶积分。离散 FCS、传感器和控制指令按各自时钟更新；采样噪声只在定义的采样时刻生成，不能因积分阶段多次求值而改变随机过程。具体耦合方案待数值设计确认。

`forward`/派生量刷新不推进时间、不采样新噪声、不移动延迟队列；只有物理推进和显式传感器采样能改变相应历史。

## 5. manager 与任务组织

沿用 mjlab 的命名、配置字典和 term 组合方式。无状态 term 是普通批量函数；有历史的 term 才使用带 `reset(env_ids)` 的对象。首版按实际任务启用所需项，选配 manager 关闭时不分配无用历史。

| 管理角色 | 职责 | 首版范围建议 |
| --- | --- | --- |
| ActionManager | 策略动作缩放、限幅和路由，输出舵面/推进指令或显式的高层控制指令。 | 必需；物理执行机构滞后与速率限制仍在 dynamics 中，只实现一次。 |
| ObservationManager | 真值/测量选择、组装、尺度和历史，输出命名组。 | 必需；物理传感器偏置/延迟不在第二处重复施加。 |
| RewardManager | 聚合跟踪、能耗、动作平滑和终止项，记录分项。 | 必需；连续奖励率乘控制 dt，一次性奖励不乘 dt。 |
| TerminationManager | 区分任务终止、时限截断与数值故障。 | 必需；保留原因及 ended mask。 |
| CommandManager | 采样和更新目标，保存目标及其计时器。 | 指令跟踪任务必需，固定目标可用简单 term。 |
| EventManager | startup/reset/interval 等事件和域随机化。 | 先支持首批任务实际需要的事件；物理写入发生在明确边界。 |
| Metrics / Curriculum / Recorder | 统计、难度调整和轨迹采集。 | 首版保留必要指标；课程/复杂采集按需求增量启用。 |

配置优先使用标准库 dataclass、普通字典及配置工厂。机型配置只包含物理模型及默认初态；任务基类定义公共 MDP，机型覆盖定义动作通道与包线；训练预设保持在训练侧，不把算法配置放进动力学模型。

任务标识注册到配置工厂，获取配置时生成独立实例，避免一次实验修改污染其他实验。优先复用 mjlab 小型注册表的必要部分，不引入自动发现插件系统或通用配置框架。

## 6. 生命周期和接口

### 6.1 创建与初始化

入口加载任务/机型配置 → 校验依赖和兼容能力 → 构建 Scene/Simulation → 解析组件名到索引 → 构建 manager/传感器和缓冲区 → 应用 startup 配置 → 初始 reset → 返回首帧观测。重置由一个层级负责调度，wrapper 不得无意再次重置并改变初始随机序列。

### 6.2 一个控制步

1. 接收 `[N, A]` 动作，校验设备与形状，ActionManager 产生控制指令。该转移使用开始时目标 `command_t`。
2. 执行 decimation 个物理子步。按计划施加物理扰动、推进执行机构和飞行状态，并更新需要高频采样的传感器；不循环逐环境推进。
3. 确保当前派生量有效，计算同一转移末态上的奖励、终止、截断和指标。这里不沿用参考实现中部分派生量允许滞后一子步的取舍。
4. 保存结束环境的最终观测、结束原因及必要统计。观测求值不得额外推进历史或重复抽取噪声；复用本时刻测量，将结束回合最后一帧提交一次。
5. 对结束环境按 env_ids 重置物理/传感器/MDP 状态：保留已保存统计，应用课程与回合参数采样，写入初态，清空历史，刷新派生量并采样首帧；未结束环境的历史不受影响。
6. 为继续飞行的环境更新下一目标 `command_t+1`，为重置环境生成新回合目标；构造返回观测。每个环境的当前帧历史只提交一次，重置环境的新回合首帧独立处理。
7. 返回批量观测、奖励、terminated、truncated、extras。extras 保留转移末态；自动重置时普通观测为新回合初态。适配器按外部契约提供最终状态与 timeout 信息。

扰动若影响当前物理转移，应在对应物理推进前施加。控制步结束后的事件必须明确属于下一转移，不能在奖励已经计算后修改当前转移末态而不刷新相关数据。奖励与最终观测使用 `command_t`，返回下一观测可使用 `command_t+1`，避免更换目标后计算上一动作的误差。

### 6.3 最小接口职责（概念级）

| 对象 | 操作 | 语义 |
| --- | --- | --- |
| Simulation | step / refresh / reset / update_parameters | 推进一个物理步、无时间推进地刷新派生量、局部重置、受控修改有效参数。 |
| Scene / AircraftEntity | 命名访问 / read / write_initial_state | 访问物理视图、解析组件，写初态后显式刷新；不提供另一套 step。 |
| ManagerBasedRlEnv | reset / step / get_observations / close | 控制步和回合编排；get_observations 默认读取已发布观测，不重复更新历史。 |
| RslRlVecEnvWrapper | get_observations / step / 必要属性 | 按公共 VecEnv 契约转换数据及 timeout；不再次施加物理限幅或采样噪声。 |

内部观测建议先用 `dict[str, Tensor]`；TensorDict 转换放在 rsl-rl 适配边界。其构造并不保证张量独立，仍需确保 rollout 写入前不覆盖底层缓存。bootstrap 使用哪个最终价值及字段由适配范围内的 rsl-rl 公共契约决定，不凭本地示例认定所有版本一致。

原生环境通过薄适配层接入 rsl-rl，动作维度和观测组元数据直接满足其公共契约。手动重置模式可后续提供，首个闭环建议只明确支持当步自动重置，减少时序组合。

## 7. 成熟能力复用与依赖策略

| 能力 | 优先复用方案 | 需要补齐的范围 |
| --- | --- | --- |
| 张量、线性代数、随机与设备执行 | PyTorch 公共接口。 | 飞行领域数据和调度，不写张量计算基础设施。 |
| 四元数、变换、缓冲工具 | 检查 mjlab 已有纯 Torch 工具及其来源/许可，优先复用可独立部分。 | 只处理选定坐标约定的薄转换；不整包引入大型机器人库。 |
| XML、配置、日志/路径 | 标准库 XML、dataclass、logging、pathlib、JSON。 | JSBSim 单位、属性、表达式、表及模型语义。 |
| manager/term 聚合 | 优先提取或适配 mjlab 后端无关部分，并保留来源与许可。 | 组件解析、物理重置、奖励计时等有差异处；复用评估后才确定具体实现。 |
| PPO、网络、存储、优化和常规检查点 | rsl-rl 公开能力。 | 环境 wrapper、必要实验元数据和任务配置。 |
| 训练环境契约 | rsl-rl 的公共 VecEnv 接口。 | Torch 批量环境薄适配，直接声明动作维度和观测组元数据。 |
| 对照动力学、配平与参考数据 | 原生 JSBSim，在离线工具中使用。 | 记录和比较结果；不能作为逐环境训练后端。 |
| 可视化/实验服务 | 后续按需求选成熟工具。 | 轨迹/指标输出连接，不自建渲染器或实验平台。 |

建议不将完整 mjlab 作为强制运行依赖：所读实现直接涉及 MuJoCo/Warp、实体索引与渲染依赖。先评估所需组件的最小依赖闭包；能独立复用则复用，不能独立复用则记录原因并仅适配必要部分。当前不声称已经确定全部 manager 可原样移植，也不承诺为复用而维护 mjlab fork。

依赖建议按功能组织：

- 后端核心：jsbsim_torch 使用 Python 标准库 + PyTorch；不导入 jsblab、rsl-rl、原生 JSBSim 或 viewer，成熟工具如需新增依赖须说明必要性。
- 训练环境：jsblab 显式依赖 jsbsim_torch，训练接入 rsl-rl 及其实际所需依赖；直接使用 TensorDict 等包时明确声明，不依赖偶然的传递安装。
- 对照/可视化/导出/开发：分别按需选配 JSBSim、viewer、导出及测试工具，不绑成核心依赖。

当前已按 CHG-008 声明核心依赖并使用 PyPI 默认来源；用户已同步依赖，CHG-009 再完成本地成员的构建/可编辑安装，未运行导入检查或功能测试。其他选配按实际需要增加。依赖使用稳定公共接口及必要兼容范围，uv.lock 记录解析结果，普通运行使用 --locked；必要兼容检查在适配初始化完成。

## 8. 架构评审条目与追踪

以下 ARC 编号是待审阅的架构约束提案，补充已有分层需求，没有自动批准实现。

其中同仓双包和训练优先原则已确认，具体接口签名、数值实现与详细目录仍可随评审调整。

| 编号 | 提案 | 关联原需求 | 审阅用例 |
| --- | --- | --- | --- |
| ARC-001 | 采用仿真/manager/适配分层，禁止底层依赖任务和训练器。 | SCP-003、FDM-001、RL-011 | TST-201 |
| ARC-002 | 模型基准只读、有效参数与动态状态分离，Simulation 唯一持有物理状态。 | FDM-008、SIM-001/004/005 | TST-202 |
| ARC-003 | Scene/Entity 为组合与视图，首版同拓扑且每环境一架飞行器。 | SCP-005、SIM-001、APP-005 | TST-201/202 |
| ARC-004 | 明确子步、派生量刷新、终止末态、指令变更、历史与重置时序。 | NUM-005/006、ENV-005～007、RL-004/005 | TST-203 |
| ARC-005 | 使用命名 manager/term 和配置工厂，按需启用，不重复机型配置。 | ENV-002～004/008/009、SCP-008 | TST-201/204 |
| ARC-006 | 仅在边界适配 rsl-rl，训练与底层物理独立。 | SCP-013、ENV-001、RL-001～005 | TST-203/204/206/218 |
| ARC-007 | 复用成熟功能，评估 mjlab 组件最小依赖后仅补必要差异。 | SCP-008/009/012 | TST-204/205 |
| ARC-008 | 构建阶段解析模型子集，训练热路径只进行批量 Torch 求值。 | FDM-009、SIM-003/008 | TST-202/204 |
| ARC-009 | 同仓独立后端包与训练环境包，后端禁止反向依赖，具备独立安装/运行与后续拆仓边界。 | SCP-014、BKE-001/010 | TST-207/109 |
| ARC-010 | 首个物理实现即支持批量语义，先通用功能、后机型，离线工具优先复用。 | SCP-015/020、BKE-002～008/013/014 | TST-208/219/301～310 |
| ARC-011 | 按同仓双包建立职责目录；物理资产、训练配置、用户入口、离线工具和分层测试各有明确位置，未实现文件不标记为可用。 | SCP-003/006/011/014/015、BKE-001/007 | TST-209 |
| ARC-012 | uv workspace 统一依赖、根环境和锁文件，成员依赖分开声明，本地后端通过 workspace source 连接，入口统一经 uv run。 | SCP-009/016、BKE-001 | TST-210/110 |

本轮验证为文档人工审阅，没有可执行测试。未来行为测试沿用 TST-101～108，并在具体实现前细化；不得将架构审阅通过写成数值或训练测试通过。

## 9. 建议优先审阅的选择

1. **模块边界**：是否认可 Simulation 唯一拥有物理状态，Scene/Entity 负责视图，manager 只处理 MDP？
2. **复用方式**：是否认可参考 mjlab 组织结构，并优先提取可独立组件，避免完整后端依赖进入核心？
3. **配置方式**：是否认可 dataclass + 配置工厂 + 小型任务注册，不引入额外配置框架？
4. **首版并行范围**：是否认可每环境单飞行器、同批同拓扑、每环境参数可不同？
5. **交互时序**：rsl-rl 为当前适配目标已确认；仍需审阅原生 Torch 环境的当步自动重置、最终观测保存与缓存时序。

上层仍按本架构评审；用户已授权通用后端实现，当前四元数/积分/局部坐标契约见第 13 号文档。机型、任务、原生轨迹和性能目标后续细化，不以历史案例限定通用接口。

已确认的同仓双包、训练优先与通用先行无需再次确认；当前测试由用户运行，后续再扩展模型及上层契约。

CHG-017 在后端增加独立 validation 包及包外 native_reference 工具，用固定源码原生模块生成/比较离线数据。运行时不导入验证包、不调用原生仿真；工具、出处、数值/单位和用户执行边界见第 14 号文档（SCP-002、BKE-015、TST-220/312/313/314）。
