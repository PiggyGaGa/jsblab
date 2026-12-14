# 目录结构与文件放置规则

## Usage guides

- [Get started: installation, training and inference](get-started.md).
- [Related research and staged development roadmap](research-roadmap.md) (SCP-006/008/011/022/023, APP-001–009, TST-390, CHG-079).
- [Task families and per-aircraft configuration](../packages/jsblab/src/jsblab/tasks/README.md), with [organization and user-run regression](../requirements/28-task-organization.md) (ENV-015–017, TST-393/394, CHG-082).
- [Flight browser viewer: aircraft, trajectory and playback controls](flight-viewer.md) (VIS-001–004, TST-372–375, CHG-072).
- [Copied mjlab source and flight binding contract](../requirements/25-copied-mjlab-flight-adaptation.md) (SCP-023, TST-233/359–363, CHG-060).
- [Workspace and dependency conventions](environment.md).
- [Architecture and requirements index](../requirements/README.md).
- [Integration verification](../tests/integration/README.md).

Navigation traceability: SCP-006/011/013/016/021/022, RL-001/006/007/009, TST-232 and CHG-057. The existing repository-layout notes are retained below.

同仓双包、uv workspace 和可编辑构建已建立。CHG-015 交付通用后端，CHG-016 已记录用户运行 51 项模块测试全部通过；训练包仍为骨架。范围及验收边界见 [通用契约](../requirements/13-generic-backend.md)。

```text
jsblab/
├── AGENTS.md                         协作约束
├── README.md                         项目入口
├── pyproject.toml                    虚拟 uv workspace 根
├── uv.lock                           共享解析结果，纳入版本控制
├── .python-version                   开发解释器选择
├── .venv/                            uv 同步时创建，不提交
├── requirements/                     需求、决策、架构、测试计划与变更记录
├── docs/                             使用与开发说明；当前为目录指南
├── thirdparty/                       用户准备的上游源码参考，不是 workspace 成员
├── packages/
│   ├── jsbsim_torch/                 独立批量仿真后端
│   │   ├── README.md
│   │   ├── pyproject.toml            后端依赖与 uv_build 配置
│   │   ├── src/jsbsim_torch/
│   │   │   ├── __init__.py           通用状态/质量/运行时公开入口
│   │   │   ├── math/                 单位、坐标与批量数学工具连接
│   │   │   ├── models/               模型描述、导入、校验
│   │   │   ├── dynamics/             物理子模型与刚体方程
│   │   │   ├── sim/                  批量状态、积分、步进、局部重置
│   │   │   ├── validation/           显式调用的离线原生数据检查/比较，不进热路径
│   │   │   └── assets/               Standalone JSBSim aircraft, engine, and system XML
│   │   ├── tests/                    后端行为验证；用户运行
│   │   └── tools/                    离线参考数据、配平连接和性能工具
│   └── jsblab/                       任务环境与训练集成
│       ├── README.md
│       ├── pyproject.toml            训练成员元数据与本地后端引用
│       ├── src/jsblab/
│       │   ├── __init__.py           最小包入口，仅含说明
│       │   ├── entity/               后端组件与状态视图
│       │   ├── scene/                飞行器与任务传感器组合
│       │   ├── sensor/               策略侧测量、噪声和采样历史
│       │   ├── managers/             MDP term 聚合与生命周期
│       │   ├── envs/                 控制周期与回合编排、通用 MDP 项
│       │   ├── tasks/                任务注册、配置工厂与任务专属项
│       │   ├── rl/                   rsl-rl 薄适配
│       │   ├── asset_zoo/            Aircraft catalog, XML assets, and configuration
│       │   ├── scripts/              训练、评估、回放和导出入口
│       │   └── utils/                少量非领域辅助
│       └── tests/                    环境与 rsl-rl 适配验证；用户运行
└── tests/integration/                跨包边界及完整训练流程验证；用户运行
```

每个已建立的职责目录使用 README 保存边界及需求—测试映射，使目录可由 Git 跟踪；不额外放置 `.gitkeep`。细分目录在有真实文件时再创建，例如 dynamics 下的气动/推进模块、envs 下的 mdp、tasks 下的具体机型。上图省略职责目录中的 README。

## 放置规则

| 内容 | 位置与规则 |
| --- | --- |
| 需求与设计决策 | requirements 是唯一需求入口；docs 解释使用和目录，不复制需求正文。 |
| 第三方源码参考 | thirdparty/jsbsim 与 thirdparty/jsbgym；来源和 checkout 与正式基线的区别见 thirdparty/README.md。只作参考，不通过私有路径导入，不改动用户 checkout。 |
| 物理计算与数据 | jsbsim_torch 的 math/models/dynamics/sim；不得依赖上层环境、奖励或训练器。 |
| Aircraft model assets | Tasks select aircraft in `jsblab.asset_zoo`. Standalone backend users can use the matching XML snapshot under `jsbsim_torch/assets`. Both supply an explicit asset root to `jsbsim_torch.models` for loading and validation. |
| 任务与算法配置 | 任务工厂在 tasks；训练预设跟随任务组织，由 rl/scripts 消费，不放入后端模型。 |
| 通用与专属 MDP | 跨任务复用项在 envs，特定任务项在 tasks；managers 只管理计算与生命周期。 |
| 实验入口与开发工具 | 面向使用者的 train/evaluate/play/export 放 jsblab.scripts；离线物理参考/性能工具放后端 tools。不建立重复入口。 |
| 测试 | 后端 tests 对应物理/批量/独立性；训练包 tests 对应 MDP 与 wrapper；根 tests/integration 对应跨包工作流。用例编号统一在 requirements/test.md。 |
| 生成数据 | 未来运行输出放明确指定的运行目录，不放 src/assets 或源码测试目录。日志/检查点/大型参考结果不默认提交；实际产生前再设置输出和忽略规则。 |

## uv 管理与后续打包

Both packages use their own uv_build metadata and a shared uv workspace.
Aircraft resources resolve relative to the selected asset root. Each package
contains a copy of the pinned XML snapshot for its own entry point.
See [environment.md](environment.md).

环境同步见 environment.md；分模块测试与可选基准命令见 [后端测试](../packages/jsbsim_torch/tests/README.md)。当前无训练入口，测试由用户运行。

CHG-017 原生模块数据生成在 tools/export_reference.py 和 tools/native_reference，比较在 jsbsim_torch.validation；只读固定第三方提交，不在第三方 checkout 内构建。命令/资源见 [第 14 号文档](../requirements/14-native-module-reference.md)，TST-311/314 已由用户运行通过（CHG-018），原生 TST-312/313 仍待执行证据。

CHG-019 的命名连续组件放在后端 sim/composition.py；执行机构组位于 dynamics/controls.py，载荷几何和聚合位于 dynamics/effectors.py，测试按模块放在后端 tests。职责仍为通用物理/运行时，示例和边界见 [第 15 号文档](../requirements/15-generic-composition.md)，关联 BKE-016～018、TST-221/315～317；新增及原有回归已由用户运行通过（CHG-020），人工审阅仍待确认。

CHG-021 的三维插值放在后端 math/tables.py，XML 连接仍归 models/expressions.py；模块测试为 test_tables_3d.py 与 test_expressions_3d.py。不同网格的配置存储和热路径边界见 [第 16 号文档](../requirements/16-three-dimensional-tables.md)，BKE-019、TST-222/318/319 与修改后回归待用户审阅/运行。

关联：SCP-014/015、ARC-009/011、BKE-001/007；人工审阅 TST-209，未来行为测试 TST-101～109。本次记录 CHG-006。
