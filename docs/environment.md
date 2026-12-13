# uv 环境与运行规则

CHG-060 current entry: [Get started](get-started.md) documents the copied
mjlab train/play workflow. Direct dependencies are declared in
[`packages/jsblab/pyproject.toml`](../packages/jsblab/pyproject.toml), including
tyro, PrettyTable, NumPy, PyYAML, typing-extensions and packaging for reused
components. Distributed launch and ONNX are optional extras. Use
`uv sync --locked --all-packages`; `train`, `play` and `list-envs` are package
console entries. The older installation/status notes below remain historical
context. Current dependency rationale and user-run acceptance are in
[contract 25](../requirements/25-copied-mjlab-flight-adaptation.md)
(SCP-008/016/023, TST-362/363). Lock resolution is complete; runtime verification
is Pending user execution. No environment synchronization was run by the assistant.

## Development tooling

Ruff is in the workspace's default `dev` dependency group. From the
repository root, run `uv run --locked ruff --version` to use the version
recorded in `uv.lock`. Run `uv run --locked ruff check` for linting and
`uv run --locked ruff format` for formatting.

本仓库统一使用 uv workspace 管理依赖和运行程序。根目录是虚拟 workspace，不生成第三个发行包；两个成员分别为 `jsbsim-torch`（导入名 `jsbsim_torch`）和 `jsblab`。

## 当前状态

两个成员使用 `uv_build>=0.13,<0.14` 和 src 布局；CHG-009 已完成可编辑构建/安装。CHG-015 后端入口导出通用状态、质量和运行时，导入会加载已声明的 Torch，不导入训练框架；模块测试/导入检查仍由用户执行。训练包尚无功能实现。

CHG-010 已将后端发行版及本地可编辑安装由 0.0.0 更新为 1.3.3，与 JSBSim v1.3.3 移植基线一致；jsblab 保持 0.0.0。后端 pyproject.toml 记录基线元数据，详见 [基线记录](../requirements/11-jsbsim-baseline.md)。本次只更新本地包版本，不添加原生 JSBSim 运行依赖，也不升级 Torch/rsl-rl 等外部依赖。

`jsblab → jsbsim-torch` 通过 `workspace = true` 指向本地成员，不从 PyPI 下载同名后端。核心依赖已声明，用户此前已执行同步；本轮同步新增安装了两个本地成员。安装成功不等于 Torch CPU/CUDA 或 rsl-rl 接口已经验证。

| 成员 | 直接依赖 | 用途 |
| --- | --- | --- |
| jsbsim-torch | torch>=2.6 | 独立后端的批量张量与 CPU/GPU 运算。 |
| jsblab | jsbsim-torch、torch>=2.6、rsl-rl-lib、tensordict>=0.7 | 本地后端、任务张量运算、训练框架及 VecEnv 观测适配。 |

两个成员均直接使用 Torch，因此各自声明，而不是依赖偶然的传递安装。Torch/TensorDict 的下限参考 [rsl-rl 公开依赖声明](https://github.com/leggedrobotics/rsl_rl/blob/main/pyproject.toml)，不固定精确版本；具体解析结果由 uv.lock 保存。NumPy、TensorBoard 等由实际解析到的 rsl-rl 依赖关系带入，当前不添加尚无直接用途的开发或显示依赖。

本机只读查询确认 NVIDIA RTX 3060 12GB、驱动 580.82.07，nvidia-smi 显示 CUDA 支持上限 13.0。该信息不代表已安装某版 CUDA toolkit，也不等于 Torch GPU 运算已验证。当前沿用 PyPI 默认来源，不增加定制 wheel、镜像或 CUDA 专用索引；Linux 的默认 PyTorch 发行可包含 CUDA 依赖，安装时以锁文件为准，兼容性仍由用户安装验证。[uv 的 PyTorch 来源说明](https://docs.astral.sh/uv/guides/integration/pytorch/)

CHG-008 已成功生成包含传递依赖的锁文件：当前 Python 3.10 分支记录 Torch 2.14.1、rsl-rl-lib 6.1.0、TensorDict 0.15.7，Linux Torch 依赖包含 CUDA 13.0 系列组件；其他 Python 范围可能对应不同分支。这是解析结果，不是包声明中的精确版本限制，也不是安装或 GPU 可用性验证。

## 单一环境入口

| 文件/目录 | 职责 |
| --- | --- |
| 根 pyproject.toml | 声明 workspace 成员。 |
| packages/*/pyproject.toml | 各包的直接依赖、Python 兼容范围及 uv_build 构建声明；实际程序入口后续按实现添加。 |
| 根 uv.lock | 整个 workspace 的统一解析结果，随依赖变更提交；由 uv 生成，不手工维护。 |
| 根 .python-version | 开发解释器选择，当前使用本机已有的 Python 3.10；不是依赖库的精确版本要求。 |
| 根 .venv/ | uv sync/run 使用的共享开发环境，不提交。 |

成员不建立自己的 .venv 或锁文件，不使用系统 pip、conda 或 uv pip 手动向项目环境补包，不通过 PYTHONPATH 或 sys.path 拼接源码。成员依赖统一经 pyproject.toml 声明，避免临时 `uv run --with` 或脚本内依赖声明产生另一套环境。uv 本身不作为 Python 包依赖加入项目。

Python 元数据当前下限为 3.10，开发解释器选择与已安装版本一致；它不是已经验证的全版本支持承诺。uv 按 Python 兼容元数据解析，必要时为不同 Python 范围记录不同版本，不强行为使用最新发行版而升级解释器。目标训练规模、性能门槛和额外平台支持仍按 DEC-007 确定。

## 依赖与锁文件

依赖声明保留必要兼容范围；uv.lock 固定本次开发环境解析结果，两者目的不同。普通同步/运行使用 `--locked`，依赖需要变化时显式更新声明及锁文件，记录原因；不自动升级整个依赖树，不手改锁文件，不另建 requirements.txt 作为第二份依赖来源。requirements/ 仍只保存工程需求。

uv workspace 共享锁文件，`--package` 用于选择成员执行上下文；成员运行默认仍属于共享环境，并不隔离其他成员已经安装的依赖。因此后端独立性测试 TST-109 必须另用用户创建的最小隔离环境验证，不能用共享环境中的成功导入代替。[uv workspace 文档](https://docs.astral.sh/uv/concepts/projects/workspaces/)

## 用户操作入口

以下命令从仓库根目录执行；安装包含 PyTorch 及可能的 CUDA 运行库。当前已有通用后端测试和可选基准，命令、资源与输出见 [后端测试说明](../packages/jsbsim_torch/tests/README.md)，尚无训练入口。

```bash
# 按现有锁文件同步两个成员；会创建/更新根 .venv
uv sync --locked --all-packages

# 查看成员运行环境的解释器版本
uv run --locked --package jsblab python --version
```

本地包构建不需要另外执行 uv build；日常 uv sync 会完成可编辑构建与安装。uv.lock 中两个成员来源已由 virtual 更新为 editable。根仍是虚拟 workspace，不增加第三个发行包。构建工具的兼容范围用于构建过程，不是训练运行依赖的精确版本限制。

CHG-009 的导入检查交由用户运行，关联 TST-110：

```bash
uv run --locked --package jsblab python -c "import jsbsim_torch, jsblab; print(jsbsim_torch.__file__); print(jsblab.__file__)"
```

目的：确认可编辑安装实际解析到本仓库两个 src 目录。预期输出分别为 packages/jsbsim_torch/src/jsbsim_torch/__init__.py 和 packages/jsblab/src/jsblab/__init__.py 的绝对路径；输出到终端，不生成文件。不使用 GPU，仅需少量 CPU/内存，预计数秒内完成，不验证物理或训练功能。该命令尚未由助手执行。

依赖新增/移除使用 `uv add/remove --package <成员名> ...`，开发工具使用相应 dependency group。仅修改声明、暂不安装时使用 `--no-sync`；随后用 `uv lock` 更新共享锁文件。当前 PyPI 来源不满足未来平台需要时，再依据证据调整索引，不复制 mjlab 的定制 wheel 或版本约束。

未来程序统一使用 `uv run --locked --package <成员名> <实际入口及参数>`；入口实现后再列出可复制的训练/评估命令。`uv run` 会同步环境，而 `--locked` 要求锁文件与声明一致；它不表示跳过环境安装或已经验证程序正确。[uv 运行文档](https://docs.astral.sh/uv/concepts/projects/run/)、[锁定与同步](https://docs.astral.sh/uv/concepts/projects/sync/)

测试仍先通知用户，给出具体用例、uv 命令、预计资源和输出位置，由用户执行；不通过 uv run 自动代跑测试、冒烟、数值对照或训练验证。

关联 SCP-009/014/016、BKE-001、SIM-002、RL-001/003、ARC-012、DEC-017；人工审阅 TST-210～212，安装/导入验证 TST-110，未来接口验证 TST-103。锁文件和安装结果不替代功能测试。变更记录 CHG-007～009。
