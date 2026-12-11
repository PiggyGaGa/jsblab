# jsblab

面向无人机强化学习的 PyTorch 批量飞行动力学与训练环境。

jsblab 的目标是用 PyTorch 重新实现 JSBSim 的飞行动力学及相关模型，使大量独立飞行环境能够在 CPU/GPU 上进行张量化并行计算，并接入 rsl-rl 强化学习框架。最终提供从飞行器建模、任务配置、并行采样，到训练、评估和策略导出的完整工作流，为通用无人机强化学习算法研究提供基础设施。

**当前状态：需求设计阶段。仓库尚未实现动力学、任务环境或训练功能。已确认同仓双包、后端训练优先及当前适配 rsl-rl，暂不适配或依赖 Gymnasium；具体功能需求确认并获得执行指令后再开始实现。**

## 项目目标

- **PyTorch 飞行动力学**：以 JSBSim 为物理建模与数值对照来源，分阶段重建六自由度运动、环境、气动、推进、执行机构及模型配置能力。
- **原生批量计算**：以环境批次作为张量的首维，让动力学、观测、奖励和重置在设备上执行，支撑高吞吐量训练。
- **可组合训练环境**：将飞行器模型与任务分离，复用观测、动作、指令、奖励、终止、随机化和课程学习配置。
- **rsl-rl 集成**：通过薄适配层接入其 VecEnv 与训练器，建立训练、恢复、评估和导出工作流；其他框架不属于当前适配范围。
- **可验证与可扩展**：通过解析算例、JSBSim 对照、训练基线和性能基准逐层验收，逐步覆盖固定翼、多旋翼及复合构型无人机。

这里的“通用”指可扩展到多种机型、任务和算法的框架能力，不代表一个策略天然适用于全部无人机，也不代表首版支持所有 JSBSim 模型。

## 同仓双包

本仓库初期维护两个独立包：`jsbsim_torch` 负责模型导入、数学/动力学、批量物理状态与推进；`jsblab` 负责 Scene/Entity、任务 manager 与 rsl-rl 适配。依赖方向为 `jsblab → jsbsim_torch → PyTorch`，训练侧另外接入 rsl-rl；后端可独立安装和运行。

`jsbsim_torch` 从首个实现起面向批量计算，优先满足并行训练及首批机型必需能力。完整 JSBSim 功能兼容不作为首个训练闭环前置；成熟离线工具优先复用。后端接口稳定、独立验收且存在独立使用需求后，再评估拆仓。详见[后端功能与优先级](requirements/10-jsbsim-torch.md)。

移植基线与后端版本已对齐为 **JSBSim 1.3.3 / jsbsim-torch 1.3.3**，采用 2026-12-12 核查的[最新正式发行版 v1.3.3](https://github.com/JSBSim-Team/jsbsim/releases/tag/v1.3.3)。版本号表示移植基线，不表示功能已经实现或完整兼容；源码提交及后续升级规则见[基线记录](requirements/11-jsbsim-baseline.md)。jsblab 独立管理版本。

目录骨架及 uv workspace 已建立：[后端包](packages/jsbsim_torch/README.md)、[训练环境包](packages/jsblab/README.md)、[目录结构与放置规则](docs/README.md)。两个成员已启用 uv_build 并以可编辑方式安装，目前仅有包入口说明，没有动力学或训练实现。

## 环境与运行

统一使用 **uv workspace** 管理两个包，共享根 `.venv` 和 `uv.lock`。成员各自声明直接依赖，jsblab 从 workspace 引用本地后端。依赖同步使用 `uv sync --locked --all-packages`，程序使用 `uv run --locked --package <成员名> <实际入口>`。详细规则与当前可用命令见 [uv 环境说明](docs/environment.md)。

已声明最小核心依赖：后端使用 `torch>=2.6`；训练环境使用本地后端、`torch>=2.6`、`rsl-rl-lib` 与 `tensordict>=0.7`。依赖从 PyPI 解析，锁文件记录具体结果，包声明保留兼容范围。依赖同步和两个本地包的构建/安装已完成，导入检查待用户执行，尚无训练入口或功能测试结果。

## 与上游项目的关系

| 项目 | 在 jsblab 中的定位 |
| --- | --- |
| [JSBSim](https://github.com/JSBSim-Team/jsbsim) | 飞行动力学模型、配置语义和数值结果的参考；训练热路径计划使用 PyTorch 重实现，而非逐环境调用 C++ 实例。 |
| [PyTorch](https://pytorch.org/) | 核心张量计算与 CPU/GPU 执行基础；使用 PyTorch 不自动意味着完整仿真可微。 |
| [rsl-rl](https://github.com/leggedrobotics/rsl_rl) | 当前目标训练框架，通过稳定公共接口和声明兼容范围的适配器接入。 |
| [mjlab](https://github.com/mujocolab/mjlab) | 借鉴其可组合环境和 GPU 训练工作流；mjlab 基于 MuJoCo Warp，jsblab 的飞行动力学后端计划基于 PyTorch。 |

JSBSim 的模型组成以其 [XML schema](https://github.com/JSBSim-Team/jsbsim/blob/master/JSBSim.xsd) 和[参考手册](https://jsbsim-team.github.io/jsbsim-reference-manual/)为依据。兼容范围需要逐项声明，不预先承诺全部 XML、属性树、系统组件和数值行为等价。

## 分层架构（规划）

| 层级 | 责任 | 需求文档 |
| --- | --- | --- |
| L0 数学与数值基础 | 单位、坐标系、旋转表示、时间、积分与数值稳定性 | [L0](requirements/01-math-and-numerics.md) |
| L1 飞行动力学与模型 | 六自由度、环境、质量、气动、推进、执行机构及 JSBSim 配置兼容 | [L1](requirements/02-flight-dynamics-and-models.md) |
| L2 批量仿真运行时 | 设备与批次管理、状态推进、局部重置、随机数及性能 | [L2](requirements/03-batched-simulation.md) |
| L3 批量任务环境 | 动作、观测、奖励、终止、随机化和课程 | [L3](requirements/04-environments-and-tasks.md) |
| L4 强化学习集成 | rsl-rl 适配、训练、检查点与策略导出 | [L4](requirements/05-rl-training.md) |
| L5 无人机应用 | 飞行控制、航迹跟踪、鲁棒性评估及机型扩展 | [L5](requirements/06-uav-applications.md) |
| 跨层质量 | 精度对照、性能基准、复现与阶段验收 | [验收要求](requirements/07-validation-and-milestones.md) |

依赖方向为 L5 → L4 → L3 → L2 → L1 → L0。L0～L2 归属 `jsbsim_torch`，L3～L5 归属 `jsblab`；底层动力学不依赖奖励函数、训练器或可视化，上层通过公开数据契约组合能力。

## 需求评审入口

从 [requirements/README.md](requirements/README.md) 开始阅读。该目录保存产品与工程需求，**不是 pip 依赖清单**。

建议先审阅[项目范围](requirements/00-scope.md)和[决策记录](requirements/08-open-decisions.md)，再沿层级检查各项需求。需求采用唯一编号，记录优先级、依赖和验收方式；已确认约束单独标注，其余仍为待评审草案。

软件框架见[整体架构草案](requirements/09-software-architecture.md)：参考本地 mjlab，说明包结构、模块职责、物理数据归属、环境生命周期、成熟组件复用及建议评审点。

首个训练闭环顺序是：数值基础 → 经对照的 C172/c172p 模型 → 批量仿真 → HeadingControlTask → rsl-rl PPO，再扩展 TurnHeadingControlTask。首批按本地 JSBGym 0.4.3 的 STANDARD 任务约定，使用 11 维观测与 3 维舵面动作；见[首批规格](requirements/12-first-aircraft-and-tasks.md)。数值/性能和学习效果的量化门槛仍待确认。

## 当前可用内容

当前提供项目/需求文档、同仓双包目录骨架及 uv workspace，已声明核心依赖、启用 uv_build 并安装两个本地包。包入口目前只有说明，尚无动力学或训练/评估入口。实现阶段继续补充模型来源、许可证、运行示例和基准报告。

## 协作与实现约束

开发分支为 `develop`，后续在该分支或由其派生的功能分支开发，不直接在 `main` 开发；分支名不使用 `codex/` 前缀。所有 commit 的标题和正文使用英语。

优先复用成熟功能，保持依赖精简，优先稳定公共接口及兼容版本范围。测试前先通知用户并提供脚本与命令，由用户运行；助手不得自行运行测试。每次变更关联需求与测试用例，状态及证据见[变更记录](requirements/changes.md)和[测试计划](requirements/test.md)。不明确的设计可参考 mjlab。完整规则见 [AGENTS.md](AGENTS.md) 及 SCP-008～012。
