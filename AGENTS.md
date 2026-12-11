# 仓库协作规则

**Always use `uv run`, not python**.

```sh

# 1. Make changes.

# 2. Type check.
uv run ty check  # Fast
uv run pyright  # More thorough, but slower

# 3. Run tests.
uv run pytest tests/  # Single suite
uv run pytest tests/<test_file>.py  # Specific file

# 4. Format and lint before committing.
uv run ruff format
uv run ruff check --fix
```


以下约束由用户明确提出，适用于本仓库后续工作。

1. 优先复用已有成熟功能。新增实现前，检查标准库、现有依赖和可复用组件；仅为不满足批量张量计算、物理语义、性能或许可要求的部分编写必要代码，记录理由，不是简单的换一个torch形式实现，而是从并行化友好的角度考虑软件功能的实现方法。
2. 保持依赖简单，优先稳定公共接口和必要的兼容版本范围，避免依赖私有 API、精确版本或大量版本分支。实验记录实际版本与参考数据来源，不把复现记录变成安装限制；确有版本限制时说明证据与原因。
3. 不自行执行测试。测试、数值对照、基准、训练冒烟和其他会运行项目逻辑的验证均先通知用户，交付测试脚本、命令、目的、预计资源和输出位置，由用户运行。只有用户明确另行授权时，助手才可代跑。用户提出此约束是为了控制运行与 token 消耗，通知后不能默认获得执行授权。
4. 每次需求、文档、代码或配置变更都关联需求编号与测试用例编号，更新 `requirements/changes.md` 和 `requirements/test.md`。报告真实状态：计划、待用户运行、通过或失败；无执行证据不得写“通过”。纯文档使用人工审阅项，不为文档变更新增可执行测试脚本。
5. 不清楚的架构、接口或工作流可参考 mjlab，优先查看本地相邻目录 `../mjlab` 的相关文件；记录参考位置及适用差异，按本项目需求取舍。
6. 当前训练接口以适配 rsl-rl 为目标，暂不适配 Gymnasium，不引入其依赖、适配器或验收要求。保留清晰的内部环境契约；后续是否支持其他框架由用户另行确定。对应 SCP-013、ENV-001、RL-001、ARC-006 及 TST-206。
7. 初期采用同仓双包：`jsbsim_torch` 为独立 PyTorch 批量仿真后端，`jsblab` 为任务及训练环境。后端不得反向依赖 jsblab 或训练框架；从首个实现起支持批量语义，优先并行训练必需及首批机型条件必需功能。接口稳定并完成独立验收后再评估拆仓。对应 SCP-014/015、BKE-001～010、DEC-015/016、TST-207/208/109。
8. 统一使用 uv workspace 管理两个成员，根目录共享 `.venv` 和 `uv.lock`，依赖在各成员 pyproject.toml 声明；程序统一经 `uv run --locked --package ...` 运行。不混用系统 pip、conda、手工路径或成员私有环境。依赖变更显式更新并提交锁文件，兼容范围不因锁文件变为精确版本限制。测试仍由用户运行；后端独立性需另用最小隔离环境验证。见 docs/environment.md、SCP-016、DEC-017、TST-210/110。
9. jsbsim-torch 发行版本与 JSBSim 移植基线保持一致，从核查时最新正式版开始移植；当前为 1.3.3 / v1.3.3，完整提交见后端 pyproject.toml 的 upstream 元数据。版本对齐不代表完整兼容，继续训练优先、逐项验收；不自动追踪 master。见 requirements/11-jsbsim-baseline.md、SCP-017、BKE-011、DEC-018、TST-213。
9. 尽量不要引入不需要的依赖


Commit messages must be written in English, including both the subject and body. This applies to all future commits in this repository. See SCP-018 and TST-216.

Development must take place on `develop` or a feature branch based on it, not directly on `main`. Branch names must not use the `codex/` prefix. Check the active branch before editing or committing. See SCP-019 and TST-217.

首批机型/任务以用户提供的 thirdparty/jsbgym（sryu1/jsbgym 0.4.3）为语义参考：C172/c172p、HeadingControlTask 与 TurnHeadingControlTask、STANDARD、11 维观测和三舵面动作。不得误用原版 17 维观测；不安装/导入 JSBGym 或因此引入 Gymnasium。thirdparty/jsbsim 当前为开发 HEAD，正式物理基线仍从现有 v1.3.3 tag 读取，不私自切换用户 checkout。见 requirements/12-first-aircraft-and-tasks.md、DEC-019/020、TST-214/215。

当前落实需求、架构、版本基线和 uv 环境配置，尚未获得开始功能代码的指令。需求文档入口为 `requirements/README.md`；SCP-008～017 定义以上约束，VAL-009 与对应 TST 审阅项记录执行依据。
