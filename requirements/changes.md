# 需求—变更—测试记录

每次需求、文档、代码或配置更新均新增记录或更新对应工作项，说明关联需求、用例、变更范围和执行状态。需求批准及代码实现授权仍以用户指令为准。

## CHG-001：建立项目与分层需求草案

- 变更范围：README、requirements/00～08 及目录入口；仅文档。
- 关联需求：SCP-001～007、NUM/FDM/SIM/ENV/RL/APP 各层需求、VAL-001～008。
- 关联用例：TST-101～108；本记录为引入追踪约束后补录，功能用例尚未实现。
- 历史状态：上一轮执行过文档链接及格式检查，没有运行功能测试；这些检查不等于功能验收通过。后续遵循新的用户执行约束。
- 证据：对话中上一轮文档检查输出；无功能测试结果。

## CHG-002：落实用户五条协作约束

- 变更范围：新增 AGENTS.md、test.md 和本记录；同步 README、范围、需求入口、环境、RL、验收及决策文档。
- 关联需求：SCP-008～012、RL-001、RL-005、ENV-001、VAL-009；更新 DEC-006 的建议。
- 关联用例：TST-001～005；涉及功能接口的未来验证仍关联 TST-103/105。
- 复用与依赖：本次仅调整文档，未新增实现或依赖；将默认精确版本固定改为公共接口及必要兼容范围。
- mjlab 参考：用户允许有疑点时参考；本次只落实协作规则，无新增需要调研的架构疑点。
- 测试状态：未运行测试；TST-001～005 待用户人工审阅，TST-103/105 保持计划状态。
- 证据：用户本轮声明及本次文档修改；无测试运行结果。

## CHG-003：参考 mjlab 整理整体软件架构

- 变更范围：新增 requirements/09-software-architecture.md，更新 README、需求入口、本测试计划及变更记录；只写文档，不创建源码骨架。
- 关联需求：ARC-001～008、SCP-003/008～012、FDM-008/009、SIM-001/003～005/008、ENV-001～009、RL-001～005、APP-005。
- 关联用例：TST-001～005、TST-201～205；未来运行验证继续关联 TST-101～108，本次不改变其执行状态。
- 参考证据：只读查看本地 ../mjlab 的架构说明、环境、sim/scene/entity、manager、任务注册/配置、rsl-rl wrapper/runner、训练入口及依赖清单。具体路径与取舍见架构文档第 2 节。
- 参考背景：读取时 mjlab HEAD 为 48d65491cc3de3a7cfa9963dcf8458e23798c1f5，实际阅读的是本地工作区；该信息不构成版本绑定或上游兼容承诺。
- 主要提案：Simulation 唯一管理物理状态；Scene/Entity 为视图；manager 组合 MDP；原生 Torch 接口在边界适配训练框架（后由 CHG-004 确定为 rsl-rl）；优先复用独立组件，核心不引入完整 MuJoCo/Warp 依赖。
- 测试状态：未运行测试、仿真、基准或训练，未编写可执行测试；人工架构审阅 TST-201～205 待用户进行。
- 当前结论：架构草案待审阅，不等于具体技术决策已批准，也不代表已获代码实现授权。

## CHG-004：确认以 rsl-rl 为训练适配目标

- 用户指令：以适配 rsl-rl 为目标。范围结论记录为已确认的 DEC-014；CHG-003 的训练适配范围由本项收敛。
- 变更范围：AGENTS.md、README、需求入口、范围、环境、RL、架构、决策、验收及测试计划；仅修改文档。
- 关联需求：SCP-013、ENV-001、RL-001/011、ARC-006、VAL-003/009。
- 关联用例：人工审阅 TST-002/004/203/204/206；未来行为验证 TST-103/105。
- 修改要点：原生 PyTorch 批量环境经薄适配层对接 rsl-rl，依赖、注册及验收按该目标精简。
- 复用与依赖：继续参考本地 mjlab 的 rsl-rl wrapper/runner 组织方式，优先复用 rsl-rl 公共能力；本次不添加依赖或实现代码。
- 测试状态：未运行测试、仿真、训练或基准；TST-206 待用户人工审阅，TST-103/105 保持计划（脚本未实现）。

## CHG-005：落实同仓双包与后端训练优先原则

- 用户指令：认可上一轮同仓双包及后续拆仓建议，明确 jsbsim_torch 优先实现并行训练所需功能。
- 变更范围：新增 requirements/10-jsbsim-torch.md；同步 AGENTS.md、README、需求入口、范围、L0～L2、架构、决策、验收和测试计划。仅修改文档，不创建源码骨架、依赖文件或额外仓库。
- 关联需求：SCP-014/015、BKE-001～010、ARC-009/010、NUM/FDM/SIM 首批子集、VAL-009/010；确认 DEC-015/016。
- 关联用例：本次人工审阅 TST-001/002/004/207/208，未来行为验证 TST-101～104/109。
- 主要修改：L0～L2 归属 jsbsim_torch，Scene/Entity/MDP/rsl-rl 适配归属 jsblab；首个物理实现即采用批量语义，后端具备独立安装/运行边界；按训练必需、机型条件必需及后续扩展梳理物理功能。
- 复用与依据：沿用先前 mjlab/JSBSim/MuJoCo Warp 调研结论并记录参考入口，优先使用原生 JSBSim 离线配平与参考数据、成熟数学及标准库工具；不增加运行依赖。
- 状态：架构原则获用户认可，具体机型、数值方案、公开接口细节及门槛仍待评审。TST-207/208 待用户审阅，其他功能用例无运行结果。
- 执行约束：未运行测试、仿真、基准或训练，本次不实现功能代码。

## CHG-006：建立同仓双包目录骨架与放置规则

- 用户指令：梳理文件夹结构。
- 变更范围：创建 packages/jsbsim_torch、packages/jsblab 的职责目录、包内 tests、后端 tools、根 tests/integration 和 docs；仅添加 README 说明，更新项目入口、架构与测试计划。
- 关联需求：SCP-003/006/011/014/015、BKE-001/007、ARC-009/011。
- 关联用例：本次人工审阅 TST-207/209；各职责目录声明未来 TST-101～109 的相关映射，不改为已运行或通过。
- 放置规则：物理模型与批量运行时归后端，Scene/Entity/MDP/rsl-rl 归训练包；后端物理资产与训练资产分离，包内行为测试与跨包集成验证分开组织。细分子模块有真实内容后再创建。
- 复用与依赖：沿用已确认目录方案，使用 README 跟踪目录；未新增依赖、打包元数据、空 Python 类或脚本。
- 状态：目录和说明已建立，尚不可安装或执行；TST-209 待用户人工审阅。未运行测试、仿真、基准或训练。

## CHG-007：采用 uv workspace 管理依赖与运行

- 用户指令：采用 uv 组织依赖和运行程序，避免环境配置混乱。
- 变更范围：新增根及两个成员 pyproject.toml、.python-version、.gitignore、uv 生成的 uv.lock 与 docs/environment.md；同步 README、目录指南、协作规则、范围、架构、决策及测试记录。
- 关联需求：SCP-009/016、ARC-012、BKE-001；确认 DEC-017。
- 关联用例：本次人工审阅 TST-002/004/210；未来环境运行验证 TST-110，后端独立性继续为隔离环境中的 TST-109。
- 配置：根为虚拟 workspace，成员 jsblab 通过 workspace=true 引用 jsbsim-torch；两成员暂不打包，只有本地依赖，无 Torch/rsl-rl 安装；开发解释器暂选现有 Python 3.10，依赖兼容范围与共享锁文件分开管理。
- 复用：直接使用 uv 官方 workspace/source/lock/run 能力，未编写环境管理脚本；来源链接见 docs/environment.md。
- 配置生成证据：执行 uv lock --offline --no-cache --no-python-downloads --python /usr/bin/python3，使用 CPython 3.10.12，成功解析 2 个本地成员并生成 uv.lock。这是配置生成，不是测试。
- 状态：未执行 uv sync/run、未安装第三方依赖、未运行测试/仿真/训练/基准。TST-210 待用户审阅，TST-110 未执行；没有声称环境或功能测试通过。

## CHG-008：增加 Torch 与训练侧核心依赖

- 用户指令：增加 torch 等最相关的依赖。
- 变更范围：后端声明 torch>=2.6；训练侧声明本地后端、torch>=2.6、rsl-rl-lib 和 tensordict>=0.7；重新生成 uv.lock，更新项目入口、环境说明、架构与追踪记录。
- 关联需求：SCP-008/009/016、SIM-002、RL-001/003、ARC-012。
- 关联用例：本次人工审阅 TST-002/004/210/211；未来用户安装验证 TST-110，接口验证 TST-103；本次未执行这些运行用例。
- 复用与来源：直接使用官方 PyPI 发行及 rsl-rl 公共依赖，不复制 mjlab 精确版本/定制 wheel；Torch 与 TensorDict 下限参考上游公开依赖声明，链接见 docs/environment.md。NumPy、日志/导出等传递依赖由 uv 自动解析，无直接用途时不重复增加声明。
- 平台依据：只读 nvidia-smi 确认 RTX 3060 12GB、驱动 580.82.07、CUDA 支持上限 13.0；未运行 Torch 或任何 GPU 运算。
- 配置生成：沙箱网络请求失败后，经授权联网执行 uv lock --no-cache --no-python-downloads --python /usr/bin/python3，成功解析 76 个包记录。Python 3.10 分支记录 Torch 2.14.1 / CUDA 13.0 系列、rsl-rl-lib 6.1.0、TensorDict 0.15.7；其他 Python 分支由 uv 单独记录。
- 状态：依赖声明及锁文件已更新，未执行 uv sync/run、未安装第三方依赖、未运行测试/仿真/训练。TST-211 待用户审阅；安装命令仍为 uv sync --locked --all-packages，结果待用户提供。

## CHG-009：启用 uv_build 与本地可编辑安装

- 用户指令：已运行 uv sync，同意执行上一轮包构建配置、入口文件、锁文件更新和同步操作。
- 关联需求：SCP-009/014/016、BKE-001、ARC-009/012；关联审阅 TST-210/212，导入检查 TST-110，后端独立性 TST-109 仍未执行。
- 修改：两个成员移除 package=false，增加 uv_build>=0.13,<0.14 的 build-system；各新增仅含说明的 __init__.py，不引入 Torch/训练导入副作用。根保持虚拟 workspace，本地后端 workspace source 不变。
- 复用：使用 uv 原生构建后端识别现有 src 布局，不编写构建脚本，不自建安装/路径管理逻辑。构建依赖范围与运行依赖分开管理，不改变现有核心依赖约束。
- 配置与安装证据：默认缓存目录受沙箱只读限制后，经授权执行 uv lock 和 uv sync --locked --all-packages；锁定 76 个包记录，成功 Built/Installed jsblab 0.0.0 和 jsbsim-torch 0.0.0，均来自本地成员。同步只新增准备并安装这两个本地包。
- 结果：本地可编辑构建/安装成功，导入检查命令、目的、资源与预期路径见 docs/environment.md。TST-110 待用户运行，TST-212 待用户审阅，没有将安装结果标记为测试通过。
- 范围：同步更新项目/包 README、目录与环境指南、架构、决策、验收及追踪记录。未运行导入检查、类型检查、测试、仿真或训练，尚未开始功能实现。

## CHG-010：对齐 JSBSim 最新正式版与后端版本

- 用户指令：jsbsim-torch 版本与 JSBSim 一致，从最新版本开始移植。
- 核查：2026-12-12 官方 latest 发布跳转 v1.3.3，发布日 2026-10-16；tag 对应提交 66f7fafc07fe13e7ede9db20873030fed2881713，PyPI 当前发行交叉确认 1.3.3。具体来源链接见 requirements/11-jsbsim-baseline.md。
- 关联需求：SCP-017、BKE-011、SCP-002、FDM-009；确认 DEC-018。关联审阅 TST-213，未来功能对照 TST-102，安装/导入检查 TST-110 仍待用户执行。
- 修改：后端 project.version 改为 1.3.3，新增 upstream 元数据及基线/升级策略文档，更新 README、范围、架构入口相关说明和追踪记录；jsblab 版本保持 0.0.0。
- 配置与安装证据：uv lock 成功解析 76 个包记录，仅更新 jsbsim-torch 0.0.0 → 1.3.3；uv sync --locked --all-packages 成功重建并替换本地后端可编辑安装，同步未升级外部运行依赖。
- 复用边界：不复制上游源码、不安装原生 JSBSim、不自动追踪 master；版本代表移植基线，功能仍从并行训练需要的子集开始，并独立记录实际覆盖与验证状态。
- 状态：版本、锁文件与本地安装已同步，TST-213 待用户人工审阅；没有运行导入检查、测试、数值对照、仿真或训练，也没有声称完整功能兼容。

## CHG-011：按本地 JSBGym 落实首批机型、任务与参考来源

- 用户指令：首批机型/任务按 JSBSim Gym 已有目标约定，已克隆 thirdparty/jsbsim；随后补充 thirdparty/jsbgym 也已克隆可作参考。
- 调研路径：初始通过本地 JSBSim README 指向原版 Gor-Ren/gym-jsbsim；用户补充后优先读取本地 sryu1/jsbgym，并以本地 0.4.3 / 80adc75514ac2cf2d7120cc436a1cbfa49ba0bc8 为任务依据。未将原版 17 维观测写入首批契约，本地参考实际为 11 维。
- 范围落实：默认 C172/c172p、先 HeadingControlTask 后 TurnHeadingControlTask、STANDARD 正奖励、三舵面动作、11 维观测、60 Hz 物理/5 Hz 控制；明确地速航迹角、原单位边界、初始化扣步与 terminated 行为，具体迁移细节供用户审阅。
- 基线检查：用户 jsbsim checkout 为 7a99f438711842fc86231ab6e3be37e184359b73 / 1.3.4.dev1；已有 v1.3.3 tag 与正式基线一致。本轮 git show 正式 tag 读取 C172/推进配置，未切换/重置/修改第三方 checkout。两个参考仓库检查时均无工作区修改。
- 模型盘点：识别 c172p 的 eng_io320、prop_75in2f、FCS 映射、1D/2D 查表、诱导动压和质量/油箱依赖；将首批模型实际依赖的 FDM-010/NUM-010 子集提升为 P0，不宣称已完成全部细节审计。
- 关联需求：APP-010、ENV-013/014、BKE-012、SCP-002/013/017；落实 DEC-001/002，新增 DEC-019/020。
- 关联用例：本次人工审阅 TST-214/215；未来行为验证 TST-111/112/102/103/105。源码盘点不标记为测试通过。
- 文档变更：新增 requirements/12-first-aircraft-and-tasks.md、thirdparty/README.md；同步项目/需求入口、任务/后端需求、基线、决策、目录说明及本追踪记录。保留用户对 AGENTS.md 的已有修改，仅追加首批参考约定。
- 执行状态：只读源码与 Git 元数据并更新文档；没有安装 JSBGym 或新依赖，没有编写功能代码或测试脚本，没有运行上游代码、测试、仿真、基准或训练。

## CHG-012：提交初始工程准备并确立英文 commit 约定

- 用户指令：撰写 commit 并提交，当前及以后的 commit 必须使用英语。
- 关联需求：SCP-018、SCP-011；关联用例 TST-216。此次同时提交 CHG-001～011 的需求、目录、uv/构建/依赖及基线/任务准备成果，仍不包含动力学或训练功能。
- 规则落地：AGENTS.md 要求提交标题及正文均使用英语；保留用户现有协作规则和修改。
- Git 范围：提交 README、协作规则、需求文档、目录说明、双包元数据和最小入口、uv.lock、解释器与忽略配置，以及第三方来源说明。两个本地参考克隆仅加入精确路径忽略规则，不提交其源码、Git 元数据或嵌套 gitlink，实际文件保持不动。
- 提交标题：Initialize uv workspace and define JSBSim training requirements。
- 提交审阅：通过只读 Git 差异、暂存清单及历史查看确认范围和英文信息；提交结果以 Git 历史为准，不将提交成功等同于功能或数值验收通过。
- 测试状态：按用户要求不运行测试、导入检查、类型检查、仿真、基准或训练，不新增可执行测试。

## CHG-013：建立 develop 分支并明确开发分支约定

- 用户指令：创建开发分支，后续不直接在 main 开发；随后明确分支名称不加 codex。
- 操作：确认 main 工作区干净且位于 66fffbd，创建并切换 develop，不创建 codex/develop、不更改 main 指向。
- 规则：在 AGENTS.md 和 README 记录 develop 或其派生功能分支开发、禁止直接在 main 开发，分支名不使用 codex/ 前缀；提交继续遵循英语标题/正文要求。
- 关联需求：SCP-019、SCP-011/018；关联审阅 TST-217/216。
- 提交：在 develop 保存本次协作规则和需求/验证追踪更新，英文标题为 Establish develop branch workflow。最终结果以 Git 历史和分支状态为准。
- 范围与状态：仅分支操作和规则文档变更，不修改功能代码，不推送远程，不运行测试、导入检查、仿真或训练。

## CHG-014：精简面向 rsl-rl 的需求与架构描述

- 用户指令：明确训练接口选择，删除已排除方案的相关需求和描述，使文档更清晰。
- 关联需求：SCP-011/013、ENV-001、RL-001/011、ARC-006、VAL-009/010；同步 DEC-014。
- 关联用例：本次人工审阅 TST-206/218，同步 TST-204/214 的描述；未来行为验证 TST-103/105 保持计划状态。
- 变更范围：README、协作规则、包及第三方参考说明、需求入口、范围、环境、训练、架构、后端、首批任务、决策、验收和测试计划；历史变更摘要同步简化，保留编号与演进关系。
- 修改要点：统一描述原生 PyTorch 批量环境到 rsl-rl 的薄适配层，删除历史候选接口及其依赖、注册、spaces 和验收的排除说明。RL-011 聚焦内部环境与训练算法解耦；JSBGym 继续仅作任务语义参考，观测、动作和回合语义保持原约定。
- 执行状态：在 develop 修改文档；未修改第三方源码、依赖或功能代码，未运行测试、导入检查、仿真、基准或训练。TST-218 待用户人工审阅，不将文档修改标记为功能测试通过。

## CHG-015：实现通用批量后端与模块测试，机型接入后置

- 用户授权：参考 JSBSim，按 requirements 实现后端并按模块编写测试，最终由用户执行；随后明确先通用功能、暂不实现特定机型，目标覆盖各类飞机强化学习任务。
- 范围调整：新增 SCP-020、DEC-021、BKE-013/014、VAL-011 和第 13 号契约；第 12 号 C172 资料转为后续案例，APP-010/ENV-013/014/BKE-012 后置，不把其维数、频率或燃油闭包固化到通用后端。
- 关联需求：SCP-001～003/006/008～011/014～017/020、NUM-001～008/010、FDM-001～006/008/009 子集及 FDM-010 瞬时属性、SIM-001～009 确定性子集/011、BKE-001～007/013/014、ARC-002/008～012、VAL-001/003/004/009～011。
- 关联用例：人工 TST-219，用户执行 TST-301～309；可选 TST-310 和隔离环境 TST-109。同步 TST-101/103/104 的已编写子集状态，不把完整验收标记为通过。
- 实现：SI/四元数/插值、完整惯量与六自由度、干标准大气、空气相对速度、通用气动系数边界、规定转速 CT/CP 螺旋桨、无隐藏记忆控制组件、严格函数 XML 子集，以及 RK4/显式连续系统/局部重置/故障隔离/快照运行时。
- 通用契约：固定非旋转局部 NED/FRD、Hamilton wxyz、float32/float64，所有连续记忆在 [N,13+S]。非重力力矩关于 CG，质量参数只在重置边界写入。没有特定机型配置、动作/观测固定维数或任务常数。
- 复用：Torch 线性代数、searchsorted、广播和标准库 XML/dataclass/unittest/argparse/JSON；不增加依赖、不更改 pyproject 或 uv.lock、不复制上游机型或完整类结构。源文件与移植差异见第 13 号文档。
- 参考：只读本地 JSBSim v1.3.3 的 FGQuaternion、FGTable、FGFunction、FGMassBalance、FGAccelerations、FGStandardAtmosphere、FGGain、FGKinemat、FGAerodynamics；没有切换第三方 checkout。
- 交付：九个模块测试文件、测试命令/资源/容差/输出说明和可选基准。同步 README、协作规则、需求/决策/验收、目录/环境及各模块说明。
- 执行状态：仅编辑和静态阅读，在 develop 保留此前 CHG-014 修改；未运行导入、类型检查、测试、仿真、基准或训练，未安装依赖。全部运行用例待用户执行，无原生数值等价、各类飞机可训练或性能通过声明。

## CHG-016：记录用户执行的通用模块测试结果

- 证据：用户于 2026-12-12 粘贴完整 unittest 输出，51 项逐项 ok，汇总 Ran 51 tests in 5.637s / OK；执行者为用户，助手未重跑。
- 关联需求：SCP-006/010/011、NUM-001～008/010、FDM-001～006/008/009 已列子集、FDM-010 属性子集、SIM-001～008 确定性子集/011、BKE-013/014、VAL-001/003/011。
- 关联用例：TST-301～309 更新为通过，共 9 个模块、51 项；TST-101/103 仅更新已覆盖子集，人工审阅 TST-004/219 不自动转为通过。
- 变更范围：新增 requirements/test-results/2026-12-12-generic-backend.md 归档来源、命令、模块数量和汇总，更新测试索引及当前文档状态；不修改代码、测试、依赖或历史执行记录。
- 环境：用户未提供实际设备、环境变量、Python/Torch/驱动版本。脚本默认 CPU 但可能由环境变量覆盖，故记录设备未确认，不认定 CUDA 验证通过。
- 边界：TST-109 隔离环境、TST-310 基准、原生 JSBSim 对照和训练验收不由此结果覆盖；5.637 s 是套件执行时间，不是吞吐基准。全部修改在 develop，仅归档用户结果，无新增运行。

## CHG-017：显式大气基线与通用原生模块离线对照

- 用户指令：在通用模块 51 项通过后继续下一步，继续遵守通用优先、暂不实现机型及测试由用户执行。
- 关联需求：SCP-002/006/008～011/017/020、NUM-001～004/008/010、FDM-001/003/009 子集、BKE-014/015、VAL-002/009/011。新增 BKE-015 定义于第 14 号文档。
- 关联用例：人工 TST-220；新 TST-311（4 项）、TST-314（9 项），原生构建/生成 TST-312 和数值比较 TST-313；共享大气代码影响 TST-305/309，建议用户执行全部回归。旧 51 项仅保留为 CHG-016 结果。
- 实现：保留默认 ISA，增加显式 jsbsim 标准大气数据 profile；不按软件版本写运行期适配分支。新配置保留正式基线的英制节点/压力/R 定义，再统一转 SI。
- 参考生成：标准库脚本从本地 v1.3.3 / 66f7fafc07fe13e7ede9db20873030fed2881713 用 git archive 导出，在新的 outputs 构建目录用 CMake/libJSBSim 生成模块数据；不切换/修改第三方 checkout、不加载飞机、不安装 Python 原生绑定、不自动执行上游测试。
- 参考模块：FGQuaternion、FGTable、FGFunction、FGStandardAtmosphere 和零地球旋转/无接触条件下 FGAccelerations 的公共 API。参考程序直接调用原生模块，不使用 Torch 输出作为预期值。
- 对照与报告：独立 validation 包严格校验模块/字段/形状/有限值/基线/假设；输出 12 项误差与通过条件、失败位置、实际 device/dtype/Python/Torch/平台/CUDA、参考数据和后端源码摘要，原生数据另带源码 archive/工具/可执行文件摘要与编译器/构建日志。
- 复用及依赖：复用原生 CMake 库、标准库 subprocess/tarfile/hashlib/JSON/unittest 和已有 Torch；未改 pyproject/uv.lock。原生工具链只用于离线生成，训练运行与已生成 JSON 的比较不需要 C++ 工具链。
- 文档：新增第 14 号需求契约，更新 README、实现范围、架构/目录、参考工具说明、测试索引/命令和本记录。两种大气配置、物理单位与原生显示转换的差异显式记录，不调大容差掩盖模型差异。
- 状态：在 develop 仅写代码/文档并静态阅读；没有编译、导入、测试、仿真、参考生成、数值比较或基准执行，无新增通过证据。具体机型、任务、完整原生轨迹和全球传播不在本次范围。

## CHG-018：归档用户执行的 64 项回归结果

- 证据：用户附件提供完整 unittest discover 输出，64 项逐项 ok，汇总 Ran 64 tests in 3.408s / OK；实际执行时间戳、设备和依赖版本未随输出提供。
- 关联需求：SCP-006/010/011、NUM/FDM/SIM 的已列通用子集、BKE-014/015、VAL-001/003/009/011；关联用例 TST-301～309/311/314，人工 TST-004/220 不自动判为通过。
- 状态更新：新增 TST-311 的 4 项、TST-314 的 9 项通过，原有 51 项回归通过，尤其更新共享初始化影响的 TST-305/309；TST-312/313 原生构建/导出/数值比较、TST-109/310 仍待执行证据。
- 归档：原样保存附件为 requirements/test-results/2026-12-12-generic-backend-64-tests.txt，SHA-256 为 741f663e8612448953728811651d8dc164a8699186051a24fd5aa29ab816d5b6，新增同名 Markdown 摘要，保留旧 51 项历史记录。
- 文档：同步测试索引、README、需求/实现/原生对照状态和测试说明；只更新用户已有结果，不改变测试条件或放宽容差。
- 执行边界：在 develop 归档及静态核对，没有修改被测代码、测试或依赖，没有重跑、编译或生成原生数据。3.408 s 仅为套件耗时，不作吞吐/加速比结论；设备未知，不认定 CUDA 验证通过。

## CHG-019：命名连续组件、执行机构组与通用力系

- 用户指令：继续开发通用功能模块；不实施特定机型，测试仍由用户运行。
- 关联需求：SCP-008～011/020、BKE-013/014/016～018、NUM-002/005～008、FDM-001/005/006/008 子集、SIM-001～005/007/011、VAL-001/003/009/011。新增需求定义于第 15 号文档，实施选择 DEC-023。
- 关联用例：人工 TST-221，新 TST-315（13 项）/316（7 项）/317（10 项）；共享导出、controls、Simulation 回调分发修改涉及旧模块回归，建议用户完整运行预计 94 项。历史 64 项通过仅对应 CHG-018。
- 连续组合：sim/composition.py 添加有序命名布局、只读阶段上下文、连续组件导数/力系组合；无第二份状态、逐环境循环或隐藏历史。布局摘要加入调用者显式模型标识，防止同宽度状态重新排序时错误恢复快照。
- 运行时参数：Simulation 优先调用可选 evaluate_with_mass_properties，每阶段传当前有效质量/CG/惯量，解决 reset 边界更新或快照恢复后闭包参数过时问题。旧三参数回调继续支持，快照格式保持 v1；固定几何和组件配置仍需调用者匹配重建。
- 执行机构：FirstOrderActuatorBank 校验/复制每环境每通道配置，复用 first_order_derivative，动态状态归 Simulation。明确连续近似与原生离散执行机构差异、积分步长及状态边界限制。
- 载荷：effectors.py 添加 sum_point_forces、ThrustArray，统一 FRD/SI 和关于 CG 的力矩；可选独立轴向自由矩与 [N,6,K] 正向映射，不推断电机/螺旋桨定律或实现分配求解器。
- 参考与复用：静态读取正式 v1.3.3 / 66f7fafc07fe13e7ede9db20873030fed2881713 的 FGForce.cpp、FGAircraft.cpp、FGActuator.cpp；不切换第三方 checkout。复用标准库、Torch 和已有积分/重置/快照/一阶导数，没有修改依赖或锁文件。
- 文档：新增 requirements/15-generic-composition.md，更新范围、入口 README、模块说明、测试命令/容差/资源、需求与决策索引和协作规则；文档变化关联 TST-221。
- 状态：develop 上仅编辑和静态检查；没有导入、类型检查、测试、仿真、构建、原生数据生成/比较或基准。新 30 项和修改后完整回归待用户运行，原生 TST-312/313 与其他独立验收继续保持待执行。

## CHG-020：归档用户执行的 94 项回归结果

- 证据：用户附件完整输出含 94 项逐项 ok，汇总 Ran 94 tests in 5.305s / OK，无失败、错误或跳过。
- 关联需求：SCP-006/010/011、BKE-013～018、NUM/FDM/SIM 已列通用子集、VAL-001/003/009/011；关联用例 TST-301～309/311/314～317。人工 TST-004/221 不自动转为通过。
- 状态更新：新增组件 TST-315 的 13 项、执行机构组 TST-316 的 7 项和载荷 TST-317 的 10 项通过；原有 64 项回归通过，尤其更新 CHG-019 修改影响的 TST-307/309。
- 归档：原样复制附件到 requirements/test-results/2026-12-12-generic-backend-94-tests.txt，SHA-256 为 0f3af6c0d298ced8787ef7d63df889c79ba252e1246f9c42d559f11987a2bc13，新增同名 Markdown 摘要；保留旧 51/64 项证据。
- 文档：同步测试索引、通用契约、README 和模块说明的当前结果；不修改实现、测试、依赖或容差。当前设备、依赖版本、源码摘要和实际执行时间戳未提供，不能认定 CUDA 或跨设备通过。
- 边界：develop 上仅归档和静态核对，助手未重跑。TST-109/310/312/313 及完整机型/训练继续待验收；5.305 s 仅为套件耗时，不作吞吐或加速比结论。

## CHG-021：通用三维查表及严格 XML 切片导入

- 用户指令：继续开发 jsbsim_torch 通用模块；沿用通用优先、测试由用户运行。
- 关联需求：SCP-008～011/017/020、NUM-007/008/010、FDM-008/009、BKE-006/014/019、SIM-001～004/007/008 已列子集、VAL-001/003/009/011。扩展 NUM-010，新增 BKE-019 定义于第 16 号文档，实施选择 DEC-024。
- 关联用例：人工 TST-222；新 TST-318（12 项）/319（10 项）。共享数学导出、表解析重构与报告增补涉及 TST-303/306/308/309/313/314 等依赖，完整 discover 预计 116 项待用户运行，原生数值比较仍需独立数据。历史 94 项仅对应 CHG-020。
- 数值：math/tables.py 增加 Table3D 并公开导出。按第三轴选择相邻二维切片，保留各自网格/尺寸和边界夹紧，再沿外轴插值；共享网格为三线性。支持标量/多维广播、单节点、非有限诊断、查询梯度及输入数据所有权。
- 并行：构建期复制/校验和填充打包，不重新采样；运行期批量索引与 batched searchsorted，不逐环境或全部切片循环。共享网格复用原有区间搜索；文档记录填充内存、临时选轴成本和未测性能。
- 导入：expressions.py 抽取旧表解析复用路径，新增严格 row/column/table 和 breakPoint 三维子集；允许切片不同网格。缺失/重复/乱序/非有限数据、未知字段、四维嵌套拒绝；保留来源摘要/单位语义，报告增补支持维数与网格策略。
- 参考：只读 v1.3.3 / 66f7fafc07fe13e7ede9db20873030fed2881713 的 src/math/FGTable.cpp/.h，特别是独立 lookup、breakPoint、GetValue(const double*) 和变网格三维示例。不切换第三方 checkout，不扩展原生参考工具格式或声称新原生数据通过。
- 复用及文档：复用标准库 ElementTree、现有 Table2D/轴/区间、Torch searchsorted/lerp/广播/索引及 unittest；未改依赖或锁文件。新增 requirements/16-three-dimensional-tables.md，同步层级需求、决策、README、模块说明和测试命令/资源/容差。
- 执行状态：develop 上仅编辑与静态检查，未运行导入、类型检查、测试、仿真、构建、原生比较或基准。无特定机型/任务/训练代码，新增与修改后验收全部交由用户执行。

## CHG-022: Generic feature-list implementation; testing deferred

- Authorization: implement the remaining generic feature-list subsets first, with testing later. No new test scripts or project-logic verification were run; new acceptance items remain Planned.
- Requirements: SCP-008–012/017/020, NUM-002–008, declared FDM-003–009/011/013 and SIM-001–008/011 subsets, BKE-003/006/008/013/014/016–018/020–026, VAL-001–003/009/011. New BKE-020–026 are defined in contract 17; decision DEC-025.
- Tests: manual TST-223; planned TST-320–328, scripts deferred. Existing 116 methods need regression after public exports, Simulation and composition changes. Historical 94 passes belong to CHG-020; CHG-021's 22 additional methods have no supplied result.
- Random/environment: explicit identity/counter/stream/episode Philox4x32-10 through public Torch arithmetic; 16-bit multiplication limbs avoid signed overflow. Steady/shear/cosine/OU wind, pure flight sampling, point inflow, Mach and normalized rates. No native RNG or Dryden equivalence claim.
- Sampled/control systems: explicit common-state memory, integer period/phase, same-pre-update reads, held RK inputs and whole-substep rollback. State-space with Torch ZOH/bilinear discretization, PID, delay, deadband and hysteresis; continuous interfaces retained.
- Propulsion: existing Propeller loads plus absolute axial-speed dynamics, body coupling and carrier-inertia conversion. No duplicated reaction torque; calibrated drive envelope is separate from native electrical/battery models.
- Assembly/parameters: strict SI generic-flight-model/v1 supports eight component kinds, named signals/width validation and FunctionGraph bindings. Reset-boundary parameter transactions and combined simulation/parameter/episode checkpoints; selected reset episodes advance or explicitly replay. Identity includes configuration and ordered control/state/schedule layouts.
- Initialization: SI Euler construction and attributed offline state/trim-result ingestion with complete memory, digest and identity validation. Native trim solving/conversion export is not automated here.
- Reuse/sources: fixed JSBSim v1.3.3 FGWinds/FGFilter/FGElectric/FGPropeller/FGAuxiliary; local mjlab random/delay/parameter lifecycle files; installed Torch Philox source header. Reuse RK4/mass/tables/loads, public matrix_exp/solve and standard-library JSON/dataclasses/hashing. No private RNG runtime, new dependency/lock change or third-party checkout mutation.
- Documentation: English contract 17, abstract JSON configuration, English implementation-status ledger, requirement/test/decision links and module responsibilities. Follow the updated AGENTS.md rule to keep progress out of README files; preserve unrelated workspace edits.
- Status: implementation written on develop, unverified. Only static reads/edits/diff checks; no imports, type checks, tests, simulation, native builds/comparisons or benchmarks. Aircraft, tasks and training integration remain outside this increment.

## CHG-023: Generic module verification scripts and reporting runner

- Authorization: the user requested scripts to verify the generic modules, superseding the CHG-022 script-preparation deferral. Execution remains with the user; the assistant did not run checks.
- Requirements: SCP-006/008–011, NUM-002–008, declared FDM/SIM subsets, BKE-020–026, VAL-001/003/009/011. Tests TST-320–328 are delivered; TST-329 covers the reporting tool, manual TST-224 covers coverage/expectations/resources/status documentation.
- Delivery: 74 methods in nine module files for random streams, wind, auxiliary flow, shafts, control systems, sampled simulation, parameters, model assembly and initialization. Shared synthetic fixtures contain no aircraft data. Full discovery statically expects 190 methods including 116 existing regressions.
- Expected values: Random123 v1.14.0 published Philox zero known-answer vector, independent scalar wide-integer oracle, hand-computed loads/frames/timing, analytical OU/filter/actuator responses, fixed-axis momentum/work and opposite-spin cases. No native output is fabricated or inferred from self-comparison.
- Reporting: tools/verify_generic.py selects all/new/individual modules, defaults to CPU, and requires explicit CUDA without fallback. It writes tests.log and summary.json with actual environment/device, IDs/failures, source hashes before/after, timestamps and resource records. Empty/incomplete discovery, failures, skips/expected failures and changing sources cannot pass; infrastructure errors and interruptions return distinct codes.
- Documentation: English verification contract 18, usage/resource/output guides, requirement/test mapping and implementation ledger. Progress remains outside README files. RNG vector source is a reference datum, not a new pinned dependency.
- Boundaries: no backend implementation or dependency/lock changes; no assistant imports, compilation, tests, simulations, benchmarks, native generation or comparisons. Scripts are Pending user execution, not Passed. Unimplemented physics and separate native/isolated/performance acceptance are not covered by these methods.

## CHG-024: Archive CPU verification failure and fix the overflow fixture dtype

- Evidence: user supplied the full 190-method runner output. 189 methods individually passed; one error, zero assertion failures/skips. unittest duration 8.719 s, overall FAILED. The existing generated summary/log corroborate CPU, Python 3.10.12, Torch 2.14.1+cu130, unchanged recorded sources and the exact failing method.
- Requirements/tests: SCP-006/010/011, BKE-024, NUM-007/008, SIM-004/005/007/011, VAL-001/003/009/011; TST-003/004/224/325/329 and individual passed groups' mappings. No whole-suite pass is recorded.
- Cause: the TST-325 callback passed only Python scalars to torch.where; default float conversion cannot represent 1e308 and raised before integrator fault injection. This was a test-fixture error, not evidence that simulator rollback assertions failed.
- Fix: use full_like(local_state,1e308) and zeros_like to preserve the float64 derivative dtype. Retain dt=10, overflow magnitude and all fault/memory assertions. No backend implementation, dependency, default dtype or tolerance changes.
- Archive: requirements/test-results/2026-12-12-generic-backend-190-tests-failed.{md,txt,json,log}; preserve the pasted output and report/log verbatim with hashes recorded in the Markdown summary. Do not rewrite the failed source record as a success.
- Status: CPU evidence supports the other 189 methods, including all existing 116. TST-325 remains Failed for the recorded run, with its fixture correction Pending user execution. TST-329 failure reporting is evidenced; a successful complete run is still pending. Native/isolated/performance/CUDA acceptance is not expanded.
- Execution: develop, static inspection and edits only. The assistant did not rerun tests, imports, type checks, simulation or builds. Recommend only the affected sampled_simulation module, using the existing reporting runner; purpose/resources/artifacts are in the archived result note. README files remain free of progress records.

## CHG-025: Archive successful sampled simulation rerun

- Evidence: the user completed the targeted CPU runner. All eight TST-325 methods passed, including the CHG-024 corrected integrator/control fault fixture; no failures, errors or skips. unittest duration 1.667 s; runner wall time 5.134 s. Environment: Python 3.10.12, Torch 2.14.1+cu130, CPU, eight Torch threads.
- Requirements/tests: SCP-006/010/011, BKE-024, NUM-007/008, SIM-004/005/007/011, VAL-001/003/009/011; TST-003/004/224/325/329. This is an evidence/status update, with no implementation or test changes.
- Archive: requirements/test-results/2026-12-12-sampled-simulation-8-tests.{md,json,log}; copy generated report/log verbatim and record artifact/source digests, timestamps and resource metadata. The corrected fixture digest matches the current file; sources were unchanged during the run.
- Status: TST-325 Passed for this CPU snapshot. TST-329 selected-module success reporting is evidenced alongside earlier failure reporting. Retain the failed full-run record; individual pass evidence now covers all 190 methods across two snapshots, without claiming a fresh successful full run. Native/isolated/performance/CUDA and manual review remain separate.
- Execution: static artifact inspection and documentation edits only; the assistant did not execute verification. Update the test index and separate implementation ledger; keep README files free of progress records.

## CHG-026: Generic plane geometry, compliant contact and assembly

- Authorization/scope: the user requested the next generic modules. Implement the next FDM-012 subset: batched translating planes, compliant point/skid loads, regularized friction and strict SI assembly. No aircraft, task, training adapter, fuel/moving-CG or wheel-constraint implementation is included.
- Requirements/tests: BKE-027–029, FDM-001/002/008/012, NUM-002–008, SIM-001–008/011, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-330/331/332 (6/9/9 methods), manual TST-225 and extended runner TST-329. Decision DEC-026, contract 19.
- Geometry/loads: copied finite configuration and unit outward NED normals; absolute stage-time plane translation, signed normal distance and ground-relative material velocity. Body-datum points include rotational velocity, unilateral spring/damper load and bounded smooth Coulomb friction. Aggregate at current CG; propagate invalid rows as NaN, including inactive contacts.
- Runtime: new point_contact kind has zero memory and strict fields/shared-or-batched shapes. Existing configuration digest binds its parameters. Existing RK4, current mass context, row faults, reset, time and checkpoints supply lifecycle without format changes. Contact plane placement is explicit and separate from atmospheric AGL.
- Reuse/reference: public Torch/dataclasses plus existing rotations/checks/point loads/composition/runtime. Read ../mjlab/src/mjlab/sensor/contact_sensor.py and terrains/primitive_terrains.py; they delegate dynamics to another engine. Read local JSBSim FGLGear.cpp at HEAD 7a99f438711842fc86231ab6e3be37e184359b73; clean file blob 8b509db923afe030301cd0c1a14ae6d1a5ffb39e matches baseline v1.3.3 commit 66f7fafc07fe13e7ede9db20873030fed2881713. No checkout switch. The penalty/friction model is an explicit approximation, not native constraint equivalence.
- Scripts: 24 methods cover hand-computed plane/load/frame/CG cases, friction work/bounds, ownership/dtype/batch/errors, exact loaded oscillator and step halving, drop energy/refinement, moving-platform stage times, free fall, reset/replay, current CG, overflow quarantine and schema identity. Extend existing runner selectors to terrain/contact/contact_simulation; generic selection becomes 98 methods and full discovery 214.
- Documentation: contract 19 contains schema, envelope, derivations, tolerances, user commands/resources/artifacts and exact sources. Update navigation/contracts, test guide/index and separate implementation ledger; README edits describe responsibilities/usage, not progress.
- Status: code and scripts written, Pending user execution; manual review pending. Old 190-method evidence remains associated with previous snapshots. Shared exports/assembly/runner regression is pending. No new dependencies, version restrictions or lock edits. Assistant performed static reads/edits and Git diff inspection only, without imports, compilation, tests, type checks, simulation, native comparison or benchmarks. Preserve existing uncommitted CHG-024/025 work on develop.

## CHG-027: Archive successful generic contact verification

- Evidence: the user completed terrain/contact/contact_simulation on CPU. All 24 methods passed (6/9/9 for TST-330/331/332), with zero failures/errors/skips/expected failures/unexpected successes. unittest duration 5.539 s; runner wall time 9.088 s. Actual environment: Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, CPU, eight Torch threads.
- Requirements/tests: BKE-027–029, FDM-001/002/008/012, NUM-002–008, SIM-001–008/011, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/225/329–332. This is an archival/status update with no code, script or dependency changes.
- Archive: requirements/test-results/2026-12-12-contact-24-tests.{md,json,log}; preserve generated report/log verbatim, record artifact/source digests, actual timestamps/resources and coverage. The report has sources_unchanged=true; static inspection confirms selected source/test, assembly/export and runner hashes match current files.
- Status: declared BKE-027–029 CPU subsets Passed for the recorded snapshot. TST-329 contact selection and successful artifact recording are evidenced. Full 214-method regression remains pending; native landing-gear equivalence, complete FDM-012, CUDA, isolated installation, performance, training and manual review are not inferred.
- Execution: the assistant only read/copied artifacts and edited requirement records on develop. No project verification was executed. Update the separate implementation ledger and test index; link actual status from the contact contract. Preserve prior evidence and all unrelated workspace edits; keep progress out of README files.

## CHG-028: Archive complete 214-method CPU regression

- Evidence: the user completed full discovery; all 214 methods Passed on CPU with zero failures/errors/skips/expected failures/unexpected successes. unittest duration 12.573 s; runner wall time 15.818 s. Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3, eight Torch threads; sources_unchanged=true. The source-set digest matches the earlier 24-method contact run.
- Requirements/tests: declared BKE-013–029 and NUM/FDM/SIM subsets in contracts 13–19, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/224/225/301–309/311/314–332. TST-329 reporting is not an additional counted method.
- Archive: requirements/test-results/2026-12-12-generic-backend-214-tests.{md,json,log}; preserve generated report/log verbatim and record hashes, actual environment, timestamps, resources and 116+74+24 coverage. Preserve earlier failed/targeted records unchanged.
- Status: full shared-package CPU regression Passed, including old methods, the corrected TST-325 fixture, contact modules and shared exports/assembly/runner. Native TST-312/313, isolated TST-109, performance TST-310, CUDA/cross-device, training, complete upstream compatibility, manual reviews and other runner branches remain separate.
- Execution: static artifact inspection, copying and English record updates on develop only. No code/script/configuration/dependency changes and no assistant verification execution. Update test statuses and the separate implementation ledger; keep progress out of README files.

## CHG-029: Prepare staged CUDA/native verification using existing tools

- Authorization: the user requested starting CUDA/native-reference verification. Preserve the established user-execution rule: prepare concrete commands and acceptance records, without assistant tests/builds/probes unless separately authorized.
- Requirements/tests: SCP-002/006/008–011/017/020, BKE-002/005/015, NUM-001–008/010 and declared FDM/SIM subsets, VAL-001/002/003/009/011; TST-226/312/313/329/333/334. New acceptance IDs reuse existing tools and add no unittest methods; full discovery remains 214.
- Delivery: English workflow 20 orders full CUDA regression, one fixed native export, CPU float64 then CUDA float64 comparison, followed by CPU/CUDA float32. State exact artifact paths, no-fallback/exit/metric/source criteria, prerequisite ordering, original tolerances, estimated resources and evidence retention. Explicitly distinguish 214 CUDA tests from the limited 12-metric independent native scope.
- Reuse/static evidence: read verify_generic.py, export_reference.py, native_reference/CMakeLists.txt/export.cpp and validation/reference.py plus pinned upstream interface declarations. Existing runner/exporter/comparator cover this stage. Local v1.3.3 resolves to 66f7fafc07fe13e7ede9db20873030fed2881713; cmake and c++ command paths exist. Toolchain usability, GPU readiness and native output have not been established by execution; no outputs/native-reference directory existed at preparation.
- Status: TST-333 and TST-312/313/334 cells Pending user execution; TST-226 Pending user review. Keep CHG-028 CPU evidence and its unchanged source snapshot. No physical code, tests, dependencies, lock metadata, tolerance, installation or third-party checkout changes. README edits provide navigation/usage only; status stays in the separate ledger and test index.
- Execution: static file/Git/path reads and documentation edits on develop only. No import, hardware probe, test, type check, simulation, native compilation/export/comparison or benchmark executed by the assistant. Preserve all unrelated and prior uncommitted work.

## CHG-030: Fix protected unit-constant access in the native exporter

- Evidence: user TST-312 execution failed at C++ exporter compilation with build exit 2. The complete log shows successful configuration/native libJSBSim build, followed by two protected-access errors for FGJSBBase::fttom at height/gravity conversion sites. Record GNU C/C++ 11.4.0, Release/two jobs; no native reference output or numerical comparison was produced.
- Requirements/tests: BKE-015, NUM-001, SCP-002/006/008–011/017/020, VAL-002/009; TST-003/004/226/312/313/334. Existing native build/export is the relevant verification; no redundant unittest or dependency is added.
- Fix: local constexpr kFeetToMeters=0.3048 replaces both protected member accesses. This exact conversion matches the archived baseline's value and backend math/units.py. Retain public native physics calls, all inputs, fixed commit, original tolerances, normal provenance hashing and fresh-build isolation. No upstream/access-control workaround or backend logic change.
- Archive: requirements/test-results/2026-12-12-native-export-build-failed.{md,log}; copy original build.log verbatim and record its digest plus failed helper/configuration hashes and logged exporter identity. Preserve the failed build tree without edits.
- Status: recorded TST-312 attempt Failed; corrected helper Pending user execution. TST-313/334 comparisons await reference generation. CUDA evidence is not inferred; CHG-028 backend CPU evidence remains associated with unchanged tested backend sources. Manual TST-226 review remains pending.
- Execution: assistant inspected logs/headers/cache/source and edited the helper/records on develop only. No build, test, import, simulation, comparison, type check or benchmark was run. Deliver the original user-run export command; it creates a fresh build and log, estimated minutes to tens of minutes with two jobs and 1–3 GB host RAM. No dependency/lock/third-party checkout changes; preserve unrelated work.

## CHG-031: Archive successful CUDA regression and corrected native generation

- Evidence: the user reported completing the corrected export. Existing artifacts establish full CUDA regression (214 methods Passed, 32.540 s, NVIDIA GeForce RTX 3060, zero failures/errors/skips) and successful corrected native helper compilation/linking/export with final attributed JSON. CUDA report records Python 3.10.12, Torch 2.14.1+cu130 and unchanged Python sources matching CHG-028 CPU regression. Native exporter records GNU 11.4.0, Release/two jobs, fixed v1.3.3 and generation timestamp.
- Requirements/tests: BKE-002/005/015 and implemented BKE-013–029/NUM/FDM/SIM subsets, SCP-002/006/008–011/017/020, VAL-001/002/003/009/011; TST-003/004/226/312/313/329/333/334 and existing module methods. Generation success is not numerical comparison success.
- Archive: test-results/2026-12-12-cuda-and-native-generation.md links verbatim CUDA summary/log and final native reference/build log, records hashes/environment/resources/timestamps and the matching corrected helper. Preserve the earlier failure and all original build directories. CUDA Python-source provenance and offline C++ helper provenance are recorded separately.
- Status: TST-333 full CUDA regression and corrected TST-312 generation Passed. TST-313/334 numerical cells remain Pending user execution; CPU float64 is next. No native parity, other-GPU, isolated, performance, aircraft/training or manual-review pass inferred. All commands/resources/outputs are in workflow 20 and the evidence note.
- Execution: static artifact/Git/source reads and copying/documentation updates only. No code/dependency change, test, build, binary execution, import, comparison, simulation or benchmark was performed by the assistant. Keep progress out of README files and preserve unrelated workspace edits.

## CHG-032: Archive successful native CPU float64 comparison

- Evidence: user comparator output and generated JSON agree that all 12 native metrics Passed on CPU/torch.float64, zero failed/nonfinite elements, unchanged tolerances. Reference digest matches CHG-031 generated/archived v1.3.3 data. Record Python 3.10.12, Torch 2.14.1+cu130, actual CPU, comparison timestamp, per-metric errors and backend-source digest; duration/resources were not reported.
- Requirements/tests: BKE-015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-002/009; TST-003/004/226/313/334. Native comparison coverage is limited to the exported rotation/table/function/dry-atmosphere/fixed-frame derivative cases.
- Archive: requirements/test-results/2026-12-12-native-comparison-cpu-f64.{md,json}; preserve JSON verbatim, record artifact/reference hashes, provenance/environment/metric errors, scope and next command. Preserve prior failed/generation/CUDA/unit evidence unchanged.
- Status: TST-313 CPU float64 Passed; TST-334 is 1/4 complete. CUDA float64 then CPU/CUDA float32 remain Pending user execution; no complete native-matrix, other-module/aircraft, performance or manual-review pass inferred.
- Execution: static artifact reads/copying and English ledger/test-index updates on develop only. No implementation/dependency/tolerance/test-count change or assistant tests/imports/builds/comparisons/simulations/benchmarks. Deliver existing CUDA float64 command with output path and estimated resources; keep progress outside README files.

## CHG-033: Archive successful native CUDA float64 comparison

- Evidence: the user reported all metrics passing; the existing CUDA float64 report records Passed for all 12, zero failed/nonfinite elements, cuda:0 / NVIDIA GeForce RTX 3060, Python 3.10.12 and Torch 2.14.1+cu130. Reference and backend-source digests match the CPU float64 cell; original tolerances are unchanged. Comparison timestamp and per-metric errors are archived; duration/resources were not reported.
- Requirements/tests: BKE-015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-002/009; TST-003/004/226/313/334. Limit acceptance to the exported native cases on this hardware/device/precision.
- Archive: requirements/test-results/2026-12-12-native-comparison-cuda-f64.{md,json}; copy report verbatim, record artifact/reference/backend hashes and environment/errors, preserve earlier evidence unchanged.
- Status: both CPU/CUDA float64 cells Passed; TST-334 is 2/4 complete. No CPU/CUDA float32 report files were present, so both remain Pending user execution. Provide existing commands/resources/output paths for those cells without inferring full matrix acceptance from the latest message.
- Execution: static reads, copying and English test-index/ledger updates on develop only. No implementation/dependency/tolerance/test-count change and no assistant tests/builds/imports/comparisons/simulations/benchmarks. Keep progress out of README files and preserve unrelated edits.

## CHG-034: Complete the native CPU/CUDA precision matrix

- Evidence: the user reported both float32 commands passing. Existing CPU and cuda:0/RTX-3060 JSON reports each record all 12 metrics Passed, zero failed/nonfinite elements, Python 3.10.12, Torch 2.14.1+cu130, explicit torch.float32 and matching reference/backend-source digests. Original float32 tolerances are retained; comparison timestamps and per-metric errors are archived. Duration/resources were not reported.
- Requirements/tests: BKE-002/005/015, NUM-001–004/010, FDM-001/003/009 declared subsets, SCP-002/006/010/011/017/020, VAL-001/002/003/009/011; TST-003/004/226/312/313/333/334. Do not expand the native subset based on matrix completion.
- Archive: requirements/test-results/2026-12-12-native-comparison-cpu-f32.json and native-comparison-cuda-f32.json, copied verbatim. The native-comparison-matrix.md evidence note links all four reports, records new hashes/environment/errors/timestamps and retains the exact common baseline/reference/backend identities. Preserve earlier raw reports and failure history unchanged.
- Status: TST-313/334 CPU/CUDA x float32/float64 matrix Passed, 4/4 cells with 12/12 metrics each. Together with CHG-028/031 full CPU/CUDA regression and generation, the planned CUDA/native execution stage is complete. Native equivalence for other modules, other devices, aircraft/training, isolated installation, performance and manual reviews remain separate.
- Execution: static reads/copies and English ledger/test-index updates on develop only. No code, dependencies, tolerances, test counts or README progress changed. No assistant tests, builds, imports, simulations, comparisons, native executions or benchmarks; preserve all unrelated workspace work.

## CHG-035: Generic fuel, variable mass and moving instantaneous CG

- Authorization: user requested fuel, variable-mass and dynamic-CG generic modules. Requirements BKE-030–032, FDM-001/002/005/007/008/010, NUM-002–008, SIM-001–008/011, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-335–338 (8/7/9/7 methods), manual TST-227 and decision DEC-027. Shared runner/device/native regression remains TST-329/333/313/334.
- Fuel/mass: copied finite bank geometry/material, kg capacity/reserve/contents, fixed specific inertia, nonnegative actual rate limits/shortage and bounded pure cold refill. Reuse one parallel-axis kernel for validated cold and gross stage composition. MassPropertiesSample carries gross values/rates/validity with explicit invalid-row fallback for solver quarantine.
- Physics: fixed-distribution co-moving removal, no arbitrary internal motion/nozzle flow. Per-stage mass/CG/inertia, CG-label position rate R*(V+c_dot), material velocity correction omega cross c_dot and explicit cancellation of I_dot angular momentum flux. Keep material air/point velocities distinct from CG position derivative; expose separate readouts. No automatic starvation-to-engine-thrust scaling.
- Runtime: FuelMassDynamics adds common-state contents/held rates, pure per-physics preparation, RK recomputation and bounded endpoint roundoff finalization. Simulation shares effective stage properties with all forces, preserves row rollback of body/fuel/controller/clock and validates initial/reset/checkpoint fuel domains transactionally. Gross/base/read_mass_sample APIs are owned; dry parameter updates remain reset-only; existing snapshot schemas retained with model identity binding the new convention.
- Assembly: optional strict root fuel requires explicit co-moving-removal acknowledgement, fixed geometry/material/default contents and named K-wide demand. Root mass is dry carrier; existing rotor axial convention applies once. Add fuel/contents, fuel/rate, mass/mass and mass/cg signals through existing bindings/functions; complete explicit initial state/file overrides defaults. No aircraft/dependency/lock/third-party mutation.
- Sources/reuse: FGTank.cpp blob 2f40e8328632b6c9c0abbc7750993830ba4cbc3d and FGMassBalance.cpp blob 6718243173d821dcf6efcd33dd6ffb649b832052 at local HEAD 7a99f438711842fc86231ab6e3be37e184359b73 match fixed v1.3.3 baseline. Read bounded drain/fill, first moments/inertia and CG-shift responsibilities. Read ../mjlab/src/mjlab/sim/randomization.py for per-world parameter ownership; its Warp/MuJoCo storage is not reused as fuel dynamics. Reuse public Torch and existing mass/rotation/point load/composition/runtime/parser/reporting facilities.
- Scripts/documentation: 31 meaningful methods cover analytic mass/rates, finite differences, open-system momentum balances, no-flow reduction, fixed-datum/logarithmic force/torque trajectories, depletion/clock, invalid-row transactions, reset/replay, gross/dry/current-CG loads, schema/signals/initialization and dtype/batch. Full discovery 245, generic 129 in sixteen files. English contract 21 documents equations, strict schema, scope, independent expected values/tolerances, commands/resources/artifacts. Update navigation and separate status/test records; README edits describe responsibility/usage only.
- Status/execution: implementation and scripts written, Pending user execution; manual review pending. Shared mass/rigid-body/runtime/assembly/public exports changed, so previous 214-method CPU/CUDA and native-matrix passes do not verify this revision. New targeted/full CPU/CUDA and shared constant-mass native regressions pending; native fuel equivalence not established. Assistant performed static reads/edits/Git diff inspection only: no tests, imports, type checks, simulations, builds/native comparisons or benchmarks. Preserve all pre-existing uncommitted work on develop.

## CHG-036: Archive fuel and complete CPU regression passes

- Evidence: user ran targeted fuel/dynamic_mass/fuel_simulation/fuel_assembly and full CPU discovery. Both Passed: 31 and 245 methods, zero failures/errors/skips/expected failures/unexpected successes, unchanged matching source-set digest. unittest durations 3.689 s and 14.711 s; runner wall times 7.308 s and 18.293 s. Actual CPU, Python 3.10.12, Torch 2.14.1+cu130, backend 1.3.3 and eight Torch threads are recorded.
- Requirements/tests: BKE-013–032 and declared NUM/FDM/SIM subsets, SCP-006/008–011/017/020, VAL-001/003/009/011; TST-003/004/227/329/333/335–338 and existing counted groups. TST-335/336/337/338 individually Passed 8/7/9/7 methods and all previous 214 methods passed together on the updated shared code.
- Archive: test-results/2026-12-12-fuel-cpu-verification.md links four verbatim artifacts: fuel-31-tests-cpu.{json,log} and generic-backend-245-tests-cpu.{json,log}. Record artifact/source hashes, environment, timestamps, durations and peak RSS; preserve earlier evidence unchanged.
- Status: declared BKE-030–032 CPU coverage and shared full CPU regression Passed. Current full 245-method CUDA and shared constant-mass native matrix remain Pending user execution. Native fuel parity, complete FDM-010, arbitrary hardware, isolated installation, performance, aircraft/training and manual acceptance are not inferred. Existing CUDA full-regression command/resources/output paths are delivered as the next check.
- Execution: static report/log reads and copying plus English test-index/ledger updates on develop only. No implementation, scripts, dependencies, tolerances or test counts changed; no assistant tests/imports/builds/simulations/comparisons/benchmarks. Keep progress outside README files and preserve unrelated work.

## CHG-037: Archive CUDA fuel regression and prepare the requested English commit

- Authorization: the user reported CUDA regression and explicitly requested writing and creating a commit. Use develop, English subject/body and the tested generic-backend scope. Preserve the separately introduced untracked jsblab environment/manager/wrapper/license files without staging them.
- Evidence: all 245 CUDA methods Passed, 38.018 s unittest /42.009 s runner, zero failures/errors/skips/expected failures/unexpected successes, NVIDIA GeForce RTX 3060, Python 3.10.12, Torch 2.14.1+cu130, eight Torch threads and sources_unchanged=true. Source-set digest matches CHG-036 CPU runs; static sha256sum checks confirm every recorded file matches the current tested contents.
- Requirements/tests: BKE-013–032, declared NUM/FDM/SIM subsets, SCP-006/008–011/017–020, VAL-001/003/009/011; TST-003/004/216/217/227/329/333/335–338 and existing counted groups. Git metadata/scope review is separate from functional test acceptance.
- Archive: requirements/test-results/2026-12-12-fuel-cuda-verification.md and generic-backend-245-tests-cuda.{json,log}; preserve original report/log verbatim with hashes/environment/timestamps/resources. All current declared method groups now have CPU/CUDA pass evidence for the matching source snapshot.
- Commit scope: generic translating-plane/contact and co-moving fuel/mass/runtime/assembly changes since the preceding backend commit, associated tests, sampled-overflow fixture correction, native exporter access fix, requirements and historical/current evidence. Exclude unrelated jsblab files, third-party clones, .venv, generated outputs/build trees and temporary commit text. No push is requested. Resulting commit identity and branch are verified in Git history.
- Status/execution: current CPU/CUDA module regression Passed. Post-fuel shared constant-mass native regression, native fuel equivalence, full FDM-010, additional devices, isolated installation, performance, aircraft/training and manual reviews remain separate. Assistant performs static inspection, archival/documentation and the authorized Git commit; no tests, imports, formatting that changes tested sources, compilation, comparisons, simulations or benchmarks are run.

## CHG-038: Port the first jsblab environment modules from mjlab

- Source: the user selected the clean `thirdparty/mjlab` checkout at `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Copy the seven source files and upstream Apache 2.0 license before applying local changes. Track the original file blobs and adaptations in [contract 22](22-jsblab-environment.md). Add the checkout to the existing pattern of locally ignored references.
- Implementation: use `ConfiguredSimulation` for the control step and selective reset. Adapt observation, reward, and termination managers for flight tensors, episode accounting, fault handling, and pre-reset transition snapshots. Adapt the rsl-rl wrapper to TensorDict observations, integer dones, final observations, and timeout flags. Runtime dependency constraints and backend physics sources are unchanged. Package metadata includes the copied license.
- Traceability: SCP-006/008–014/020, SIM-001/004–008, ENV-001–007/011, RL-001/003–005/011, ARC-004–007/011, VAL-003/009. Review source and dependency boundaries under TST-228/205/206/218. Exercise the native environment and rollout storage under TST-339/340, within TST-103.
- Status: TST-339/340 Pending user execution. Contract 22 provides the CPU command, acceptance expectations, resources, and log destination. TST-228 awaits manual review. Full aircraft tasks, PPO training, and final-observation PPO bootstrap remain Planned. No project verification was executed by the assistant.

## CHG-039: Anchor the jsblab CPU test command at the repository root

- Evidence: the user-run command Failed in unittest discovery. The matching raw traceback was saved under `thirdparty/outputs/`. From the `thirdparty/` working directory, the relative test path resolves to a nonexistent location. The [archived traceback](test-results/2026-12-12-jsblab-env-discovery-failed.log) preserves the original output.
- Correction: the contract 22 command resolves the parent checkout root and runs the existing `test_env.py` entry point directly. The runtime and test methods are unchanged. The next log stays under the root `outputs/`.
- Requirements and status: SCP-010/011, VAL-003/009, TST-003/004/339/340. The failed invocation ran zero tests. Both test cases remain Pending user execution. The assistant did not execute the test script.

## CHG-040: Archive the successful jsblab CPU run

- Evidence: the user ran the direct-script command from CHG-039. All seven tests Passed on CPU in 0.078 s of unittest time, with zero failures, errors, or skips. The [archived log](test-results/2026-12-12-jsblab-env-cpu.log) is a verbatim copy of `outputs/jsblab-env-cpu.log`. Its SHA-256 is `42be3e535fc8f7e6ffb454ebd5ccab53849d43715f1a6ab2558705e37e9f5a1c`. The log was written on 2026-12-12 at 21:35:25 +08:00 according to its filesystem timestamp.
- Workspace context: develop was at `440177b096e46847d8cd456ac271b2b25d17c26e` with the jsblab port in the working tree. Local Python 3.10 environment metadata lists Torch 2.14.1, rsl-rl-lib 6.1.0, and TensorDict 0.15.7. The log did not print runtime versions, peak memory, or a tested-source digest.
- Acceptance: TST-339 Passed 5/5 and TST-340 Passed 2/2 for the initial CPU portion of TST-103, covering the environment and rollout storage contracts in CHG-038. Traceability includes ENV-001–007/011, SIM-001/004–008, RL-001/003/004/011, ARC-004–006, SCP-010/011/013, and VAL-003/009. TST-228 manual review, PPO training, and final-observation PPO bootstrap remain separate.
- Execution: archive the user log, preserve the failed discovery evidence, and update the test and implementation ledgers. The assistant did not rerun the suite.

## CHG-041: Define the two milestones and extend generic task composition

- Scope: SCP-021 and DEC-028 record the user's order. Complete the required generic functionality in both packages before the C172P training and inference demonstration. TST-229 reviews the scope, dependencies, and acceptance gates.
- Reuse and sources: copy and compare `managers/action_manager.py` and `managers/event_manager.py` from `thirdparty/mjlab` at `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Retain the upstream action split/history and ordered reset dispatch. Substitute named Torch controls and backend-managed reset candidates for MuJoCo-specific operations. Record file blobs and license in [contract 23](23-generic-milestone.md).
- Implementation: named policy and fixed control mapping, optional affine scale/offset and bounds, diagnostics, and selective action history. Compose reproducible reset hooks using existing backend `CounterRandom` identities and episode counters. Add the owned, indexed `Simulation.read_initial_state` accessor. The existing reset validation commits candidate state before advancing episode keys. No dependency or numerical integration change.
- Requirements and tests: SCP-008–014/020/021, ENV-001/002/006–009, SIM-004/005/006/011, ARC-004–007, VAL-003/009/011. TST-341/342 add three methods each. The shared command includes TST-339/340 for a total of 13 methods.
- Status: new checks and the environment regression are Pending user execution. TST-229 is Pending user review. Historical passes retain their recorded source scope. No project verification was run by the assistant.

## CHG-042: Port history and seeded noise for generic observations

- Copy provenance: copy and compare `utils/buffers/circular_buffer.py` and `utils/noise/noise_cfg.py` from `thirdparty/mjlab` commit `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Retain the circular history backfill and additive noise transforms. Use a single history buffer per delayed term and reuse the backend's CounterRandom API. Blob IDs, license, and deviations are recorded in [contract 23](23-generic-milestone.md#observation-history-delay-and-noise).
- Implementation: optional fixed control-step delay, term-major flattened history, and group-controlled uniform and Gaussian noise. A control step advances history once and saves the completed transition. Selective reset backfills the selected rows and cached reads leave history unchanged. Noise keys use physical ticks and runtime episodes. No backend physics or dependency changes.
- Traceability: SCP-008–014/020/021, ENV-003/006–008/010, SIM-006, RL-003/004/006/010, ARC-004–006, VAL-003/009. TST-343/344 add three methods each. The shared command covers TST-339–344 for a total of 19 methods.
- Status: Pending user execution for the new cases and current regression. CHG-040 remains evidence for the previous source. No project verification was run by the assistant.

## CHG-043: Prepare the complete Milestone 1 acceptance suite

- RL-005 implementation: opt into `FinalObservationPPO` using rsl-rl's public configured algorithm hook. Bootstrap only timeout rows from their final pre-reset observations, preserve recurrent state, log the original reward, and use the existing runner and rollout storage. Reviewed mjlab's local `src/mjlab/rl/runner.py` for integration. Its checkpoint and export behavior is separate from the current validation.
- Acceptance entry points: use a single user-run script for CPU, CUDA, and isolated backend checks. Reuse the existing backend regression runner, v1.3.3 comparator and archived baseline, and throughput benchmark. The isolated check uses the published backend example and public runtime interface. Source manifests, per-check statuses, and logs are written to fresh run directories.
- Requirements and tests: SCP-001/002/010/011/013/014/021, ENV-005/006, RL-001–005/010, BKE-001/015, SIM-009, VAL-002–005/009–011. TST-345 adds three methods and TST-346 adds one. The closure checks also use TST-109/228/229/310/313/333/334/339–344.
- Status: user chose to execute the checks. Current suite and baseline measurements are Pending user execution, with signoff awaiting the reports and manual review. No backend physics, dependencies, or numerical tolerances changed. The assistant checked shell syntax and source references without executing the acceptance commands.

## CHG-044: Archive Milestone 1 CPU/CUDA acceptance and correct the isolation probe

- User execution: environment/PPO 23/23 Passed on CPU. Backend 245/245 Passed on CPU and CUDA, and all four native precision/device cells Passed 12/12 against the archived JSBSim reference. Both throughput workloads finished with zero faulted rows. Actual versions, devices, timings, and matched source/reference hashes are recorded in [Milestone 1 evidence](test-results/2026-12-12-milestone1.md).
- Isolated package evidence: both invocations Failed at the check that the backend import sits below `sys.prefix`, after installation and import. The local uv cache contains the wheel's recorded package entry. Revised TST-109 compares the imported module to the installed wheel manifest and excludes workspace imports. It retains the checks that jsblab and rsl-rl are absent and the public runtime checks execute in isolation.
- Traceability: SCP-001/002/010/011/013/014/021, ENV-001–011 declared subsets, RL-001–006/010, BKE-001/015, SIM-009, VAL-002–005/009–011. TST-310/313/333/334/339–346 Passed for the stated scope. TST-109 has two retained failures and the corrected run is Pending user execution. TST-228/229 require manual signoff.
- Scope and execution: preserve CPU, CUDA, and failure logs and manifests. Change only the isolation probe and documentation. The assistant inspected and archived results and did not rerun verification.

## CHG-045: Close Milestone 1 after the isolated runtime and static reviews

- User execution: TST-109 Passed 1/1 in 1.471 s on the corrected isolated wheel probe, `isolated.oEazGX`. Preserve the CHG-044 failures and archive the new log, status, and manifests. Before/after manifests match and differ from the CPU/CUDA snapshot only for the corrected isolation test. [Closure evidence](test-results/2026-12-12-milestone1.md).
- Static review: the assistant checked all 11 mjlab source blobs and port notices, the byte-identical license and jsblab package metadata, the one-way runtime dependency, and the declared Milestone 1 and C172P acceptance boundaries. TST-228 and TST-229 Passed static review. The live runtime evidence comes from the user's commands.
- Requirements and status: SCP-006/008/010–014/020/021, BKE-001/003/008/010, ARC-005/007/009/011, VAL-009–011, DEC-028, TST-109/228/229. Milestone 1 Passed for the declared generic scope, using the CPU, CUDA, and native results in CHG-044 and the isolated pass in CHG-045. C172P training and inference remain Milestone 2. No code, tests, or dependencies changed in this archival update.

## CHG-046: Put the aircraft catalog and XML in jsblab

- Decision: follow the mjlab application/engine boundary raised by the user. The aircraft catalog, physical XML, referenced engine files, and model configuration belong to `jsblab.asset_zoo`. A jsblab task chooses the aircraft and supplies its XML entry point and root to `jsbsim_torch.models`. The standalone backend can consume caller-supplied assets.
- Reference: local `thirdparty/mjlab` at `447b0edb93844cc6ea25ff1a0aab8dd8ee173730`. Reviewed G1's `asset_zoo/robots/unitree_g1/g1_constants.py`, adjacent `xmls/g1.xml`, and `tasks/velocity/config/g1/env_cfgs.py` selection. Preserve JSBSim's aircraft/engine layout in the jsblab asset root.
- Scope: update the ownership and placement documentation for Milestone 2. Keep the existing acceptance evidence for Milestone 1. Actual C172P XML import, resource loading, and source verification follow TST-112.
- Traceability: SCP-007/012/014/021, FDM-007–009, ARC-011, BKE-012, TST-112/230. TST-230 is a manual documentation review, Pending user review.

## CHG-047: Start C172P integration with the aircraft XML source reader

- Reuse JSBSim v1.3.3 `src/models/FGPropulsion.cpp` and `src/input_output/FGModelLoader.cpp` as the reference for engine/thruster file lookup. Use the standard-library XML parser, Path, and SHA-256 for source loading. Preserve mounting and fuel-feed data in the airframe XML and identify referenced documents by their resolved file paths.
- Add the backend's caller-supplied XML source entry and the jsblab C172P selector. Check the airframe, IO-320, and fixed-pitch propeller against the baseline blobs from commit `66f7fafc07fe13e7ede9db20873030fed2881713`. The current catalog opens the supplied asset root. Package distribution of the aircraft and the SI model/physics translation are subsequent steps.
- Traceability: SCP-002/007/008/014/017/021, BKE-006/012, FDM-005/008/009, ARC-011, APP-010, VAL-002/009, TST-112/347. Add six source-loading tests and a user-run command. TST-347 is Pending user execution. The assistant performed static source and hash inspection.

## CHG-048: Convert C172P geometry, mass, and fixed liquid tanks to SI

- Source semantics: review JSBSim v1.3.3 `FGAircraft.cpp`, `FGMassBalance.cpp`, `FGTank.cpp`, and `FGXMLElement.cpp` for native defaults, structural coordinates, inertia-product signs, point loads, and liquid-tank inertia. Reuse the existing unit converter, `MassProperties.from_components`, and `FuelTankBank`. Geometry and tank positions use the common FRD datum, and fuel stays separate from the dry mass.
- Implementation: read the SI wing and tail geometry, named locations, empty-aircraft mass/inertia, point loads, and fixed liquid tank subset from the generic aircraft XML. Build batched dry mass and fuel components without a second dynamics implementation. Engine fuel routing, powered forces, and task integration follow separately.
- Traceability: SCP-002/008/014/017/021, NUM-001/002, FDM-002/004/008–010, BKE-012/025/030–032, APP-010, VAL-001/002/009, TST-112/347/348. TST-348 adds five methods. The combined 11-method command is documented in contract 23. Status is Pending user execution. The assistant performed static source and arithmetic inspection only.

## CHG-049: Copy the pinned JSBSim XML snapshot into both packages

- Copy the JSBSim v1.3.3 aircraft, engine, and system XML into `jsblab.asset_zoo` for task selection and `jsbsim_torch/assets` for standalone callers. The tagged commit is `66f7fafc07fe13e7ede9db20873030fed2881713`. Keep all shared paths and filename case. The standalone `aircraft/mk82/` ordnance directory falls outside the aircraft snapshot.
- Each root contains 223 aircraft XML, 92 engine XML, and 30 system XML, plus 13 accompanying source notes and two attribution files. Record the 360 file hashes in `JSBSim-SHA256SUMS` and preserve upstream bytes with scoped Git attributes.
- Traceability: SCP-006/007/011/014/017/021, FDM-008/009, ARC-011, BKE-012, VAL-009, TST-112/349. TST-349 Passed static inventory, per-file comparison against the tagged Git blobs, and SHA-256 verification for both destinations. No project tests or simulation were executed.

## CHG-050: Load aircraft through a shared declarative catalog

- Replace the C172P-specific source loader with `aircraft_catalog.json` and a common `jsblab.asset_zoo.load_aircraft` entry. Register C172P and C172R with the same fields and keep the original package-level C172P function as a compatibility entry.
- Default to the bundled jsblab asset root, allow an explicit root, and reuse the backend XML reader and existing snapshot SHA-256 manifest. Verify both the names and contents of the resolved source files. Additional models use the same declarative record.
- Scope covers aircraft selection and XML source provenance. C172P remains the Milestone 2 flight integration target. The C172R entry also exercises the shared source-loading path.
- Traceability: SCP-002/007/008/014/017/021, FDM-008/009, BKE-012, ARC-011, VAL-009, TST-112/347/348/349/350. TST-350 adds three methods. The 14-method suite is Pending user execution. Static checks covered registry paths, manifest matches, and syntax of the user-run shell block.

## CHG-051: Require aircraft examples to validate the reusable framework

- The user clarified that every aircraft example serves the construction and verification of a reusable software framework. Express model and task differences through data, registration, and shared configurable components. Record the reusable requirement supported by each framework extension.
- Record this standing decision in `AGENTS.md`, SCP-022, and the Milestone 2 contract. Traceability includes SCP-008/011/020–022, ARC-005/011, VAL-009, and TST-231.
- Documentation only. TST-231 is Pending user review and adds no executable test.

## CHG-052: Build batched fixed-pitch propeller loads from aircraft XML

- Read mounting, axial inertia, advance-ratio tables, coefficient scales, helical-tip Mach tables, and P-factor from the selected airframe and external propeller XML. Reuse the existing scalar and triplet unit readers, quaternion rotation, internal table parser, batched lookup, propeller, and dynamic shaft. This establishes one reusable path from XML to propeller loads.
- Use the C172P baseline tables to exercise signed thrust and optional Mach correction. Preserve the existing body/shaft momentum convention and use a stage-local P-factor shift. Document the positive-speed and forward-inflow envelope and remaining engine and assembly work in contract 23.
- Traceability: SCP-002/008/014/017/021/022, NUM-001/002/010, FDM-005/008/009, BKE-012/023/025, ARC-011, VAL-001/002/009, TST-308/323/327/351. The five new methods, combined 19-method XML suite, and targeted legacy regression are Pending user execution.

## CHG-053: Route naturally aspirated piston power and fuel through the shared runtime

- Read piston parameters and airframe feed lists from JSBSim v1.3.3 XML. Use the native steady intake, swept-volume, mixture-efficiency, and loss terms through the shared SI boundary. Preserve warm-running speed dynamics with the existing propeller, shaft, mass, and transactional runtime. The common routed fuel composition holds delivered rates and supports bounded same-priority fuel sharing in XML engine order.
- Test independent C172P engine and C172R fuel-calibration calculations, multi-consumer fuel redistribution, and C172P thrust, shaft, fuel, checkpoint, and partial reset in one batch. Source inputs and the staged model envelope are documented in contract 23.
- Traceability: SCP-002/008/014/017/021/022, NUM-001/002/010, FDM-002/003/005/008–010, SIM-004/005/007/011, BKE-012/023/025/030–032, VAL-001/002/003/009, TST-352–354. Status: Pending user execution.

## CHG-054: Assemble airborne XML aerodynamics and the shared tracking task

- Compile XML control summers and surface scales, select explicit kinematic detents, and reuse the function/table graph for aerodynamic forces and moments. Bind current CG, atmospheric conditions, propeller-induced flow and sampled angle-of-attack history. Document the fixed airborne profile and reference paths in contract 23.
- Build heading and random-turn tasks through manager configuration with the 11 reference observations, three named controls, STANDARD reward, a 299-transition finite horizon, and per-environment reset draws. The C172P settings are a task data record.
- Traceability: SCP-008/013/014/021/022, FDM-004–009, NUM-001/002/010, SIM-004/011, ARC-005/006/011, APP-010, ENV-001/003/005–007/013/014, BKE-012/019/025, VAL-002/003, TST-111/112/355/356. Status: Pending user execution.

## CHG-055: Add checkpoint training, standalone inference, and unified Milestone 2 verification

- Use public rsl-rl runner checkpoint and export APIs, retain training and source metadata, and provide a TorchScript inference CLI and held-out task evaluation. Check deterministic actions against the checkpoint actor and support training-state resume.
- Reuse the pinned C++ reference exporter for a short open-loop C172P trace and record a separate aircraft comparison report. Provide one acceptance entry for integration, backend and environment regression, PPO training, checkpoint resume, standalone inference, and native and tracking acceptance in full mode.
- Traceability: SCP-002/013/021/022, RL-001–009, APP-001/002/010, ENV-013/014, BKE-012, VAL-002/003/005/006/009, TST-102/105/106/111/112/357/358. Status: Pending user execution.

## CHG-056: Correct the gross-mass accessor in the C172P integration test

- The first unified run on 2026-12-13 reported 245/245 successful backend methods and 30/31 successful aircraft methods. The failed TST-354 method raised an `AttributeError` before calling the simulation step because it read `mass_properties` as an attribute. Preserve both results and the run identifiers in the test ledger.
- Call `Simulation.mass_properties()` before and after stepping. Check the small fuel loss against the gross mass change with an explicit absolute tolerance. The production backend matches the source bytes from the successful backend regression.
- Traceability: FDM-002/005/010, SIM-004/005/011, BKE-012/031/032, VAL-001/002/003, TST-354. The corrected test and the remaining unified stages are Pending user execution.

## CHG-057: Add README Get started and training/inference documentation

- Preserve the existing root README content and add a Get started section with documentation links, uv workspace setup, a small CPU PPO example and exported-policy inference. Add `docs/get-started.md` for output files, a larger CUDA example, random-turn selection, evaluation metrics and training-state resume. Add usage navigation to `docs/README.md` without replacing its existing notes.
- Reuse the existing `jsblab.scripts.train` and `jsblab.scripts.infer` interfaces; no implementation, dependency or executable test is added. Check commands and file names by reading these modules and the tracking task. Resource allowances are planning estimates; no training, inference, numerical comparison or tests are run for this change. Existing runtime evidence and implementation status are unchanged.
- Traceability: SCP-006/011/013/016/021/022, RL-001/006/007/009, TST-232. Status: Planned; pending user manual review. Runtime acceptance remains under TST-357/358.

## CHG-058: Follow mjlab training parameters and experiment paths

- Record the user's parameter-convention rule in AGENTS.md and SCP-023. Reference `../mjlab/src/mjlab/scripts/train.py` (`TrainConfig`, `launch_training`) and `../mjlab/src/mjlab/rl/config.py` (`RslRlBaseRunnerCfg`). Reuse standard-library argparse, datetime and pathlib, with no dependency additions. There is no need to copy mjlab's CLI library or its MuJoCo and multi-GPU setup to implement these conventions.
- Replace the training CLI's required `--output` with `--log-root` (default `logs/rsl_rl`), `--agent.experiment-name` (task group `c172p_track`) and `--agent.run-name`. Generate the same local timestamp and optional suffix convention as mjlab. Print and record the resolved run directory and labels. Reject existing directories before environment construction; same-second collisions cannot overwrite old runs.
- Align common flags to `--env.num-envs`, `--agent.max-iterations`, `--agent.num-steps-per-env` and `--agent.seed`. Match mjlab's default iteration budget (300), rollout length (24) and seed (42); retain the flight environment's batch default (64). The previous training flag spellings are removed from examples and callers. Flight-only `--random-turn`, single-device `--device`, and explicit-source `--resume RUN` remain existing differences; regex checkpoint discovery, multi-GPU launch and registry-based task selection are separate integration work. Inference arguments retain their existing semantics.
- Update README, the usage guide, the milestone contract and the unified workflow to consume generated run directories. Add three CLI/path checks and update unified discovery from 31 to 34 methods. The implementation ledger and test index track this revision separately from earlier evidence.
- Traceability: SCP-006/008/011/012/013/016/021–023, RL-001/006/007/009, TST-232/358/359. TST-359 and the changed TST-358 flow are Pending user execution. Commands, purposes, resource estimates and evidence paths are in `tests/integration/README.md`. No tests, training, inference or numerical comparisons were executed by the assistant.

## CHG-059: Audit actual mjlab functionality reuse beyond CLI names

- Correct the interpretation of the user's instruction in AGENTS.md and SCP-023: reuse applicable functionality, configuration, interfaces and lifecycle, with minimal requirement-backed backend adaptations. The CHG-058 argparse change only aligns selected names/defaults and is not full reuse.
- Statically compare the current jsblab implementation with the adjacent mjlab reference and the initial port provenance. Contract 24 records eight findings, source pairs, concrete effects and remediation direction. In particular, training omits the runner log directory and bypasses standard periodic checkpoints; configuration, registry, resume and generic manager/utility paths retain custom alternatives.
- Distinguish necessary physics/control/asset bindings from generic changes. Preserve existing accepted reset, RNG and timeout-value contracts while replacing unnecessary framework variants. Record the reference commit identities and the reason to port licensed reusable source instead of importing the complete MuJoCo/Warp package.
- Traceability: SCP-008/011/012/013/014/022/023, ENV-001/003/005–007, RL-001/006–009/011, ARC-005/006/011, TST-233. This change updates documentation and collaboration rules only. Remediation and manual review are Planned. No runtime code, dependencies, tests or previous evidence were changed, and no verification executing project logic was performed.

## CHG-060: Adapt the user's copied mjlab source to jsbsim_torch

- Start from the user's full source replacement, recording pre-edit file digests in `requirements/references/mjlab-copied-source-2026-12-13.sha256`. Retain source notices, Apache text, BSD attribution and a modification notice. Correct copied module namespaces and preserve applicable configuration/registry/manager/runner functionality rather than the earlier reduced interfaces.
- Replace MuJoCo/Warp initialization and scene/entity/simulation connections with the existing `ConfiguredSimulation` and native model loader. Preserve one held-control runtime call per policy step, numerical fault quarantine, pre-reset owned snapshots, indexed reset candidates, explicit reset state via options and seeded backend identity semantics. Keep copied action/event/command/curriculum/metrics/recorder APIs. Reuse copied observation buffers/noise and global reward scaling; adapt only dtype, keyed RNG and flight diagnostics.
- Reuse actual typed train/play configuration, task-first tyro parsing, the copied registry and task importer, standard runner logs/config snapshots, periodic `model_<iteration>.pt`, checkpoint resolver and agent resume fields. Add flight source/task identity checks, example aircraft/task data and a headless flight recorder. Keep the accepted FinalObservationPPO hook unchanged. TorchScript export and bounded checkpoint/export evaluation use common task assembly.
- Declare direct dependencies needed by copied modules. Follow the reference's tyro bound; keep optional multi-GPU and ONNX dependencies in extras. Update uv.lock without installing packages. The first offline attempt lacked cached metadata; lock resolution then succeeded with package-index access and later offline updates. No dependency-version pin or MuJoCo/Warp runtime dependency was added.
- Replace the old environment test fixture and CLI checks with current interfaces, retaining independent physics/timeout targets. Supply 25 core methods and an additional real-flight training/resume/export method. Update existing milestone scripts, the 27-method aircraft-only selection, README/Get started, source/binding contracts and the implementation ledger. Unsupported robot/rendering modules remain outside flight discovery; per-substep metrics and MuJoCo model recomputation requests fail explicitly.
- Traceability: SCP-006–014/016/022/023, ENV-001–008/010/011/013/014, RL-001–009/011/012, SIM-004–006/011, ARC-004–007/011/012, BKE-012/023/025, APP-010, VAL-003/005/006/009, TST-233/339–346/355/356/358–363. All new/changed execution checks are Pending user execution. TST-233 needs manual review. No tests, project imports, training, rollouts, benchmarks or numerical comparisons were executed by the assistant. Historical pass evidence is unchanged.

## CHG-061: Archive the user-run CPU port smoke and failed source guard

- Read the existing `outputs/mjlab-port/smoke.ryBGSH` evidence after the user's successful-test report. All 26 methods Passed across groups of 18, 3, 4 and 1. Record actor parameter change `0.0012832283973693848`, exact export equality, zero rollout faults and resumed iteration 1 to 2.
- Preserve the original overall Failed shell status: nine inactive robot Python files were removed between the before/after manifests. No retained Python file changed; current files match the after manifest. Archive logs, status, manifests, dependency tree, run metadata and training metrics without copying large checkpoints or altering original evidence.
- Traceability: SCP-006/010/011/013/014/023, ENV-001–008/010/011/013/014, RL-001–009, SIM-004–006/011, VAL-003/005/006/009, TST-233/345/346/355/356/358–363. Functional CPU checks Passed; source guard Failed; clean rerun and broader acceptance Pending user execution. TST-233 remains Planned manual review. No assistant tests, training or numerical comparisons were run.

## CHG-062: Remove unrelated copied robot examples and presets

- Delete 32 files belonging to cart-pole, Yam cube lifting, G1/Go1 task configuration, humanoid/legged environment templates, the humanoid pretrained demonstration/downloader and G1 motion conversion. Record paths and pre-deletion SHA-256 values in `requirements/references/removed-mjlab-robot-content-2026-12-13.sha256`. Previously removed robot assets remain part of CHG-061 evidence and are not counted again.
- Remove robot aliases from the retained scene exporter and robot spawn selection/state/imports from the retained terrain visualizer. Remove absent task names from the discovery blacklist, preserving exclusion of retained velocity/tracking references. Consult the corresponding adjacent mjlab task and tool source; do not replace reusable manager/registry/runner behavior.
- Preserve potentially reusable command, trajectory, actuator, sensor, terrain, viewer, model-variation and utility components. Preserve JSBSim assets, upstream references, licenses, manifests and historical evidence. Contract 26 records exact scope and future-use rationale; retained backend-specific references are not advertised as supported flight functionality.
- Review uv/package configuration and console entry points: the active dependency set is already minimal and no removed demo is a console command. Distributed launch and ONNX extras remain relevant. No dependency/lockfile change or new executable test is needed. Update source notice, requirement navigation, adaptation boundary, implementation ledger and manual/regression acceptance records.
- Traceability: SCP-008/011/012/013/014/022/023, ARC-005/006, RL-001–009, VAL-003/005/006/009, TST-233/359/362/363/364. TST-364 manual review is Planned; the existing CPU port smoke is Pending user execution for this revision. Static reference/file inspection, whitespace inspection and shell syntax checks do not constitute runtime acceptance. No assistant tests, project imports, training or numerical checks were run; earlier pass/failure evidence is unchanged.

## CHG-063: Inspect retained robot specializations and test scope

- Correct the overly broad first-pass decision to keep complete task directories. Delete the remaining articulated locomotion and humanoid motion-imitation packages, including their export/evaluation runner and script. Remove arm differential IK, tendon randomization/actions and tactile-array sensing. The second deletion manifest records 23 additional complete files; selected pre-edit hashes record partial edits.
- Remove built-in muscle configuration/implementation, grouping/export entries, spec builder and XML type detection/documentation. Remove six primitive stair/stepping-stone/narrow-beam classes, their presets and locomotion terrain sets, exports, obsolete constants and tool slider hints. Repair sensor viewer and discovery references. Preserve mature generic managers, command interfaces, registry and runner functionality.
- Inspect matching adjacent mjlab task, actuator and terrain source. Keep PD/DC/learned control laws, motor/delay/saturation references, generic heightfields/obstacle geometry and flight-relevant sensor/viewer components for concrete future uses. These old backend bindings remain unsupported by the flight runtime. Preserve native backend, aircraft assets, attribution, third-party reference sources and historical acceptance evidence. Dependency and lock metadata do not change.
- Audit actual project tests and verification scripts: no robot-only suite is present. Keep flight environment/task/PPO/CLI tests and native actuator, terrain/contact, effector and other physics checks; their assertions cover reusable flight behavior. Remove the humanoid tracking evaluator with its task. Update contract 26, adaptation map, source notice, terrain README, requirement navigation, test plan and progress ledger.
- Traceability: SCP-008/011/012/013/014/022/023, ARC-005/006, RL-001–009, VAL-003/005/006/009, TST-233/307/316/317/330–332/359/362/363/365. TST-365 manual review is Planned; existing flight CPU smoke is Pending user execution for CHG-063. No tests, project imports, training, numerical comparisons or benchmarks were run by the assistant. Historical evidence is unchanged.

## CHG-064: Remove copied jsblab terrain generation and preserve native contact

- Follow the user's explicit removal scope, superseding the earlier generic-terrain retention decision. Delete all eight files in `packages/jsblab/src/jsblab/terrains/` and `scripts/visualize_terrain.py`; remove associated cached bytecode if present. Record the nine source/document paths and pre-deletion hashes in `requirements/references/removed-jsblab-terrains-2026-12-13.sha256`.
- Remove `randomize_terrain` and `reset_root_state_from_flat_patches` from copied MDP events because they depend on the old terrain origin/level/type/patch interface. Remove the renderer's stale terrain-curriculum example. Keep independent terrain-height/raycast sensor references. Selected pre-edit hashes are in `requirements/references/terrain-reference-partial-edits-2026-12-13.sha256`.
- Inspect the adjacent mjlab terrain entity/generator, visualizer and event source. The difference is omission of the unused MuJoCo subsystem, without a replacement terrain framework or changes to generic managers/registry/lifecycle. Preserve all native `jsbsim_torch` files, including ground queries, point-contact physics, assembly, tests and verification tools, and keep upstream checkouts, licenses and historical evidence intact. No dependency/lockfile change is necessary.
- Update contract 26, copied-source adaptation boundary, source notice, requirements navigation, implementation ledger and test records. Reuse the existing 25-method flight core and 24-method native contact verification scripts; document their commands, purposes, resource estimates and evidence locations. Add only a manual review item, not a new executable inventory test.
- Traceability: SCP-008/011/012/013/014/022/023, ARC-005/006, BKE-027–029, RL-001, SIM-004–006, VAL-003/009/011, TST-330–332/359/362/366. TST-366 manual review is Planned; runtime checks are Pending user execution. No assistant tests, project imports, training, numerical comparisons or benchmarks were run. Static source inspection, shell syntax and file-hash comparisons are not runtime acceptance.

## CHG-065: Document quick and Milestone 2 training, inference and continuation

- Expand the root README Get started section into separate CPU quick-workflow and single-GPU Milestone 2 training recipes. Include training, checkpoint inference and continuation for each budget, plus full-horizon exported-policy inference for the larger run. Keep the existing setup/navigation and content outside Get started.
- Follow the existing task-first typed CLI, task registry and mjlab-style run/checkpoint conventions. Check parameter names and defaults against `scripts/train.py`, `scripts/play.py`, `tasks/flight/config.py`, `rl/config.py`, `rl/runner.py` and the installed rsl-rl `OnPolicyRunner` source, without importing or executing project logic. Use 8 environments × 4 rollout steps × 2 updates for CPU workflow validation and 256 × 24 × 300 for the larger CUDA experiment.
- Explain timestamped directories, actual checkpoint selection, matched task/model identity and the exported policy's run-directory layout. State that resumed `max-iterations` adds updates: two more after iteration 1 end at 3; 300 more after iteration 299 end at 599. Restore training state into fresh simulation episodes, not an exact simulator/RNG trajectory. Include resource planning estimates, report locations and the distinction between a training budget and policy/milestone acceptance.
- Traceability: SCP-006/008/011/013/016/021–023, RL-001/006/007/009, VAL-005/006/009, TST-367. This change is documentation only: no runtime code, dependencies, lockfile or executable tests are changed. TST-367 manual review is Planned; no tests, project imports, training, rollouts or numerical checks were run. Historical execution evidence is unchanged.

## CHG-066: Reconcile post-cleanup progress and existing Milestone 2 evidence

- At the user's request, reconcile documentation that was deliberately left unchanged during the intervening source-cleanup turns. Contract 26 now records removed actuator/EntityData/variant/Warp/MDP model-field adapters and obsolete MuJoCo diagnostic/export resources, retained pure tensor functions and manager lifecycle, lazy sensor/viewer exports, project defaults and source attribution. Preserve the user's explicit choice to retain optional MuJoCo sensor/viewer bindings as future port references; do not represent them as native flight capabilities.
- Record 26 additional complete-file deletions from existing temporary source backups in `requirements/references/post-terrain-cleanup-2026-12-13.sha256`, plus a current jsblab source/test/script/workspace metadata snapshot. Update the copied-source adaptation map, requirements navigation, progress ledger and test plan. These are records of earlier authorized source edits; this review changes no runtime implementation.
- Recover existing aircraft/backend evidence: `cpu.oiRI8v` Passed 31 aircraft methods, 245 backend methods and its source guard. This establishes the corrected historical TST-354 outcome. Static comparison finds 81 of the backend report's 82 source/input entries unchanged, with only `uv.lock` differing; the current aircraft-test file matches its recorded hash. Preserve the earlier failed CHG-056 attempt.
- Recover `full.VxEiY6`: historical 23-method environment/PPO regression, six-criterion short native trace and legacy 300-update CUDA training/export records. Its status stops at `train Passed`; no inference/baseline/resume conclusion or failure cause is inferred. Preserve the distinct CHG-061 26-method CPU functional passes and Failed source guard. Archive original statuses/logs/reports/reference data without checkpoint binaries or event files.
- Snapshot the current `jsblab-run/v2` CUDA experiment `2026-12-13_17-45-04_milestone2`: 256 environments, 24 rollout steps, 300 requested updates, seed 42; run/config/event artifacts and `model_0.pt` present. No completion/export/evaluation evidence is present in that snapshot. Do not claim process liveness, exact current iteration, convergence or complete Milestone 2 acceptance. Record versions separately from dependency requirements.
- Traceability: SCP-006/008–014/022/023, ENV-001/003/005–008, RL-001/006/007/009, VAL-003/005/006/009, TST-233/354/357–363/368/369. Manual reconciliation TST-368 and future optional-import checks TST-369 are Planned; current regression and complete CUDA/policy acceptance remain Pending user execution. No tests, project imports, training, inference, numerical comparisons or benchmarks were run. This change updates documentation/evidence only; runtime code, dependencies and executable tests are unchanged.

## CHG-067: Record the user's 38-epoch training progress

- Record the user's report that the current CUDA training run has reached 38 epochs. Preserve the reported terminology without deriving an exact zero-based learning/checkpoint index or equating optimizer epochs with learning iterations.
- Clarify that the previously observed `model_0.pt` is an artifact snapshot, not live iteration accounting: the configured save interval is 50 learning iterations. Keep that historical snapshot intact and add the later user update to the progress/evidence and test records.
- Traceability: SCP-006/010/011, RL-001/007/009, VAL-005/006/009, TST-358/363/368. Training completion, export, tracking evaluation and continuation acceptance remain Pending user execution; no new test is marked Passed. Documentation only: no tests, project imports, training or inference were run, and runtime code/dependencies are unchanged.

## CHG-068: Prepare the accumulated aircraft and framework work for commit

- Prepare the user-requested English commit covering the aircraft XML catalog, batched piston/propeller/fuel/aerodynamic/FCS integration, copied mjlab flight framework, task registry, typed training/play/resume/export, cleanup, documentation and archived user evidence. Keep ignored logs, checkpoints, analysis outputs, environments and third-party checkouts local.
- Run the existing adjacent Ruff 0.16.1 through uv without dependency changes. Apply safe fixes and scoped formatting to changed/new Python files, retaining two-space copied-flight-source indentation and four-space backend/test/tool indentation. Replace three assigned policy lambdas with equivalent local functions and move the flight recorder import to the import block. Do not enable unsafe fixes or run project logic.
- Record formatting and explicit `E4,E7,E9,F` checks Passed for 129 selected files, Python 3.10 AST parsing Passed, both JSBSim asset checksum manifests Passed, and Git whitespace inspection Passed. The unrestricted Ruff rule set retains platform/style findings (Failed); no full-lint-clean claim is made. See `requirements/test-results/2026-12-13-precommit-static.md` and the pre-commit source manifest.
- Preserve upstream asset/license and archived log bytes through explicit `.gitattributes` rules. Their original CRLF/trailing spacing is excluded from whitespace checks, rather than rewriting checksummed assets or execution evidence.
- Clarify that CHG-066 source-byte comparisons describe the earlier review snapshot, before this static cleanup. Preserve original execution evidence and distinguish it from current runtime acceptance. No tests, project imports, simulation, training, inference or benchmarks were run; runtime regression remains Pending user execution. The running training process was not signaled, restarted or reconfigured.
- Traceability: SCP-008/010/011/014/022/023, ENV-001–008, RL-001/006/007/009, VAL-009, TST-354/357–363/368–370. Static checks have the scoped outcomes above; user manual review and runtime acceptance remain separate.

## CHG-084: Prepare the task organization and editable-assets commit

- User instruction: write an English commit, commit the accumulated changes and push to the remote. Prepare the CHG-079–083 research/roadmap documentation, objective-based task relocation/scaffolds and removal of fixed asset-checksum enforcement on develop for a normal origin/develop push.
- Review tracked deletions and all untracked additions: include only source, documentation, requirements, source-provenance text and updated existing verification files. Keep dependencies, uv.lock, AGENTS.md, raw experiment outputs, environments and third-party checkouts unchanged.
- Static checks Passed: scoped Ruff formatting and E4/E7/E9/F/I checks for 22 changed/new Python files, shell syntax for both changed runners and whitespace. Prior source-only records cover Python 3.10 parsing, 13 preserved definition ASTs, the unchanged registration loop and JSON/path/reference inspection. This does not claim unrestricted lint, type checking or runtime equivalence.
- Traceability: SCP-006–014/018/019/022/023, ENV-015–017, FDM-008/009, APP-001–009, TST-390–397. TST-397 content review is Planned; runtime regressions remain Pending user execution. No tests, imports of project modules, simulation, training, inference, benchmarks or numerical comparisons are run. Publication outcome is established by Git after the commit rather than predicted by this record.

## CHG-083: Allow edited aircraft assets without fixed checksum manifests

- User request: determine whether the backend JSBSim-SHA256SUMS file was added locally, and remove added checksum enforcement so asset edits do not fail a fixed baseline check. Git history identifies its first addition in f760e65; the local upstream JSBSim tree contains no such manifest.
- Delete the backend and jsblab manifest copies. Simplify the shared aircraft catalog loader to delegate directly to the existing XML reader; catalog records select only XML entries, and current XML references determine dependencies. Preserve source digests as provenance/model-ID metadata without a fixed expected checksum comparison.
- Replace the two existing rejection tests with editable airframe/propeller and changed aircraft-local engine-reference cases; retain other validation and test counts. Remove the deleted manifest path from the existing verification runner's input inventory. Its within-run source guard is distinct from a fixed upstream baseline and remains unchanged.
- Update asset READMEs, contract 23, test index and progress ledger. Replace the leftover robot asset README with the actual flight asset/editing instructions. Record that backend/task asset roots are independent, and that old checkpoint/export model-identity checks remain unchanged and may reject changed model bytes.
- Traceability: SCP-006/007/008/010/011/014/022, FDM-008/009, BKE-008/012, TST-395/396. Runtime acceptance is Pending user execution; manual review is Planned. No dependency changes, project imports, tests, training, inference, simulation or numerical comparisons are run by the assistant. Preserve historical TST-349/350 evidence without treating the old rejection policy as current acceptance.
- Static maintenance Passed: scoped Ruff format/correctness/import checks and Python 3.10 parsing for the two changed Python files, JSON/catalog entry-path inspection, manifest removal and asset-README link inspection, runner shell syntax and whitespace. Existing aircraft test counts remain 19 XML plus 8 piston methods. These source-only checks do not accept TST-395 runtime behavior.

## CHG-082: Organize task families and relocate basic flight control

- User instruction: implement the proposed task folders and revise README tables; subsequent steering merges attitude/flight-state control and explicitly names the family basic_control.
- Move existing flight configuration into basic_control/basic_control_env_cfg.py plus config/c172p/{__init__,env_cfgs,rl_cfg}.py. Split existing MDP definitions into commands, observations, rewards, terminations, events and metrics with common exports. Preserve function/class bodies, IDs, experiment names, numeric settings, checkpoint/report contracts and the copied registry/importer; add no legacy alias or duplicate registration.
- Create tracking, takeoff_landing, navigation and multi_agent scaffold packages with no registered tasks. Document objective boundaries, scenario/configuration dimensions and the difference between task directories and cross-cutting research workstreams. Update README family/roadmap tables and detailed docs without claiming new task capabilities.
- Reuse adjacent mjlab tasks/velocity/{velocity_env_cfg.py,mdp/,config/go1/} structure. Add contract 28 and source digests; update current source mapping, the implementation ledger and existing test imports/CLI configuration checks. Preserve historical audit paths and failed/pending evidence; tests and existing runner counts/tolerances are not reduced.
- Traceability: ENV-015–017, SCP-006/008/010–014/022/023, APP-001–009, TST-393/394. TST-393 is Planned; TST-394 and all changed-source runtime acceptance are Pending user execution. The assistant edits/parses source text only and runs no project imports, tests, training, inference, numerical comparisons or benchmarks. Dependency declarations and lockfile are unchanged.
- Static maintenance: 13 relocated function/class ASTs and the registration-loop AST match HEAD; four future packages contain only docstrings. Python 3.10 parsing and scoped Ruff format/correctness/import checks Passed for 20 files, plus shell syntax and whitespace. [Exact scope and limits](test-results/2026-12-14-task-layout-static.md); no runtime acceptance is inferred.

## CHG-081: Remove the README Collaboration section

- Remove the Collaboration heading, its paragraph and section-local traceability note from the root README at the user's request. Preserve the remaining README content and all collaboration rules in AGENTS.md and requirements.
- Traceability: SCP-006/008/010/011/018/019/023, TST-392. Status: Planned (pending user manual documentation review). Documentation only; no executable test, runtime source or dependency changes. No tests or project logic are run.

## CHG-080: Add method recommendations and mjlab/jsblab roadmap status

- User request: expand the README Development roadmap table with the previously discussed suitable method types and mjlab status. Show upstream mjlab reuse separately from jsblab implementation to avoid conflating a reusable framework with validated flight capabilities.
- Preserve five stages/references and add classical/RL/hybrid recommendations, identifying stage 2 as numerical/performance validation rather than controller selection. Add a dated capability snapshot to the implementation ledger and link the README summary to it. The explicit request for status columns permits this narrow README snapshot; detailed progress remains in requirements.
- Extend docs/research-roadmap.md with per-stage method choices, reuse boundaries and inspected adjacent mjlab source paths for runner/VecEnv, events/curricula, observations/noise/buffers, simulation and camera/raycast sensing. Preserve existing user-run evidence limits and distinguish zero-action baselines, components, complete tasks and native sensors.
- Traceability: SCP-002/005–008/010–014/022/023, APP-001–009, VAL-001–009, TST-391. Status: Planned (pending user manual documentation review). No runtime source, dependency, test script or execution result changes; no project imports, tests, training, inference, numerical comparisons or benchmarks are run.

## CHG-079: Document related research and a staged development roadmap

- User request: place the preceding research/project and staged-development tables in the README, and provide a detailed guide under docs for subsequent development.
- Add English README tables covering NeuralPlane, Planax, FALCON-S, FW-JSBGym, Gym-JSBSim, TensorAeroSpace and DiffAero, followed by five stages: basic control/fair comparison, dynamics credibility/efficiency, robustness/adaptation, configurations/complex flight, and hierarchical/perception/multi-aircraft tasks.
- Add docs/research-roadmap.md with primary sources, research questions, qualified experimental findings, reuse opportunities, prerequisites and deliverables; link it from the README and docs index. Keep current implementation progress and execution evidence in their existing requirements records.
- Reuse the existing application/validation contracts and mjlab ownership/lifecycle rather than introducing runtime conventions or dependencies. Consult adjacent ../mjlab/README.md for the framework documentation boundary. Source claims distinguish paper evidence from repository descriptions and physical stepping from complete training; the roadmap does not establish RL superiority or new capability acceptance.
- Traceability: SCP-002/005–008/010–014/022/023, APP-001–009, VAL-001–009, TST-390. Status: Planned (pending user manual documentation review). No executable tests, runtime code, dependency changes, project imports, training, inference, benchmarks or numerical comparisons are introduced or run.

## CHG-078: Prepare the native flight viewer commit and develop publication

- Prepare the user-authorized English commit and normal push to origin/develop, covering the accumulated native viewer, common telemetry, fixed attitude/native controls, Plotly spatial paths, optional dependency/metadata fixes, notices, requirements and user-run verification scripts/evidence. Exclude ignored raw logs/checkpoints/outputs, environments and third-party checkouts; retain only the explicitly archived small text/JSON evidence.
- Format and statically lint all 23 changed/new Python files with Ruff, using scoped E4/E7/E9/F/I checks; parse those sources as Python 3.10, inspect shell syntax and tracked whitespace. These static operations Passed and import no project modules. No tests, figure generation, browser/server, simulation, policy or training are executed.
- Traceability: SCP-008/010/011/014/016/023, VIS-001–012, VAL-009, TST-389. New viewer/Plotly runtime and browser acceptance remain Pending user execution; preserve historical user passes and failures at their recorded revisions. TST-389 is a manual/static commit-scope review, with no executable test added. Publication outcome and commit identifier are reported after Git completes.

## CHG-077: Add optional Plotly spatial trajectory panels

- Follow the user's explicit authorization to add Plotly to the viewer extra. Update uv.lock metadata without syncing/installing the project. Keep headless imports and core/backend dependencies independent; add no exact install pin or custom frontend.
- Compose Viser add_plotly and public Plotly Scatter/Scatter3d into two independent left-column spatial panels with actual ENU paths, equal metric scales, oldest-retained/current markers and per-plot Fit controls. Keep the central fixed Attitude display and move attribute time-series plots to the auxiliary History tab, retaining mjlab's full plotter.
- Share the existing bounded FlightTrail, add display-only revision/generation metadata and throttle normal chart redraws at 2 Hz while retaining every control-sampled point. Refresh context changes immediately and preserve chart navigation otherwise. Keep task data, model identity and physics/control clocks unchanged.
- Add TST-385–387 script/service/geometry/lifecycle coverage and TST-388 browser acceptance, update the existing user runner and write Plotly JSON evidence during user execution. Traceability: VIS-011/012, SCP-008/013/014/016/022/023, ENV-001, RL-006, NUM-002/003, VAL-009. Runtime/manual acceptance Pending user execution; no assistant project import, tests, figure generation, viewer/service/browser, inference or training.
- Record static formatting/scoped lint, Python 3.10 syntax, shell/whitespace checks and lock metadata separately in test-results/2026-12-14-spatial-trajectory-static.md. Recover/archive the earlier cpu.EqRnkf overall Passed rerun (15 backend, 12 viewer, 8 panel tests plus headless/source guard); it predates flight-display/spatial stages and does not accept later changes. Preserve the original failed attempt.

## CHG-076: Separate attitude and position displays using native Viser components

- Default the main 3D view to fixed-origin Attitude with a separate camera distance; keep true world positions and bounded trajectory data for selectable Trajectory mode. Hide world grid/trail in Attitude and preserve per-client camera offsets/presets per mode. View changes do not step or change physics.
- Move position/ground-speed curves to a native dockable panel and retain complete mjlab ViserTermPlotter functionality. Add a public initial-selection helper to show existing flight curves by default, without altering legacy caller defaults. Reuse native main/panel docking and cleanup.
- Compose existing read-only number/vector/checkbox/text widgets, processed-command sliders and declared energy capacity progress bars. Bind real per-row fuel capacities through aircraft metadata; expose public command bounds. Keep unknown, nonfinite or unbounded data truthful and do not fabricate actual feedback or clip displayed physical values.
- Extend the existing user-run script, real Viser/native service check and metadata tests; add test_flight_display.py. Update usage/requirements, reuse provenance and notice mapping. No new dependency, version pin, custom instrument/front-end, Plotly, second 3D viewport or task panel.
- Traceability: VIS-008–010, SCP-008/012/013/014/022/023, ENV-001, RL-006, NUM-002/003, VAL-009, TST-381–384. Runtime/manual acceptance is Pending user execution; no assistant tests, viewer/service/browser, inference, training or simulation are run. Earlier cpu.lSE1Pg failure and unverified batch fix remain explicitly recorded.
- Static source/API inspection, scoped formatting/lint, Python 3.10 syntax, shell syntax and whitespace checks are recorded in test-results/2026-12-13-flight-display-static.md. These do not replace user runtime/manual acceptance.

## CHG-075: Correct batched display quaternion composition

- Review and archive cpu.lSE1Pg: 15 backend state/simulation tests Passed; viewer suite Failed with 11 successful methods and one rank-mismatch error in the batched NED-to-ENU test. Preserve the original overall failure and distinguish the unreached panel/headless/source-guard stages.
- Expand the fixed frame quaternion to the body quaternion shape in the display adapter before calling existing backend multiplication. Extend the same test method across scalar/singleton/multi-row/nested batches and float32/float64. No backend quaternion or physics behavior change, dependency change or new test method count.
- Traceability: VIS-002/003, NUM-002/003/004, TST-372–374/376–378. Scoped static formatting/lint Passed; corrected runtime acceptance Pending user execution. The assistant ran no tests, viewer, inference or simulation. See test-results/2026-12-13-flight-viewer-first-run.md for evidence, retry command and resource/output estimates.

## CHG-074: Record user-reported common panel browser operation

- Record the user's successful play/browser display report after CHG-073. Mark only the startup/display portion of TST-379 Passed (user-reported); preserve the remaining manual checklist, TST-376–378 automated checks and TST-380 notice review as Pending user execution/review.
- Traceability: VIS-001/005/007, VAL-009, TST-379. Documentation/evidence only; no runtime code, dependency, executable test or README progress change. The assistant ran no viewer, inference, simulation, training or tests. See test-results/2026-12-13-flight-panel-browser.md.

## CHG-073: Add common flight panels and update package notices

- Build task-independent Flight/Controls/Systems/History/Playback tabs with native physical readback. Reuse mjlab's actual ViserTermPlotter and overlays lifecycle, keeping its plot selection/history/cleanup functionality. Preserve shared playback and introduce lazy Viser-package exports so plotting does not import retained MuJoCo bindings. Do not instantiate task-target, reward, tracking-error or success panels.
- Separate heading/track, air/ground speed, referenced heights and requested/processed/actual control semantics. Add aircraft-owned named-state presentation bindings and public action-term clipping diagnostics. Bind shared piston rotor/fuel state metadata without aircraft-name branches; unsupported physical feedback stays N/A. Cache reads between control samples, clear histories across resets/selection, add camera presets and selected snapshot to session output.
- Update LICENSE.jsblab with project identity and 2026 contribution/modification attribution while preserving the original Apache body and mjlab notice. Update NOTICE.jsblab with current source reuse, backend/panel adaptations and distinct Isaac Lab/JSBSim asset boundaries; preserve per-file attributions and LICENSE.isaaclab.
- Extend the existing user-run viewer script and add TST-376–378 tests plus TST-379 browser review and TST-380 notice review. Traceability: VIS-005–007, SCP-008/012/013/014/022/023, ENV-001, RL-006/009, NUM-002/003, VAL-009. Runtime/manual acceptance is Pending user execution. No assistant tests, project imports, server, viewer, inference, training or simulation are executed; no new dependency is added.
- Static formatting, scoped correctness/import lint, Python 3.10 syntax, shell syntax, whitespace and original license-text preservation checks Passed; evidence and limits are recorded in test-results/2026-12-13-flight-panel-static.md. These do not replace runtime or manual review.

## CHG-072: Adapt mjlab Viser playback to the native flight backend

- Add opt-in `play --viewer viser` while retaining default headless evaluation, existing task/policy loaders and model identity checks. Reuse BaseViewer scheduling, speed/action/reset lifecycle and extract actual upstream Simulation-folder widgets into one helper shared with the retained MuJoCo viewer. Record adjacent source paths, commit, file hashes and minimal differences in contract 27.
- Render a generic configurable FRD aircraft, ENU pose, local navigation reference grid and bounded current-episode trajectory using Viser primitives. Add ordered owned subset reads to the backend's existing read_state API, selecting before host transfer. Follow the selected environment with camera orbit preserved; clear trajectory across reset/row discontinuities. Keep clocks, contacts, physics and model identity unchanged.
- Add the optional Viser extra and update uv.lock metadata without syncing/installing the project. The offline metadata attempt failed because cached dependencies were incomplete; online resolution succeeded. No exact dependency pin, direct MuJoCo/Warp/mjviser dependency or custom frontend is added. Preserve license attribution and original optional binding references.
- Add TST-372–374 unit/integration scripts and TST-375 manual browser acceptance with commands, resource estimates and evidence locations. Describe the interactive session report separately from fixed-rollout policy acceptance, paused startup, step budget, cleanup, direct control-step display and deferred plots/meshes/interpolation.
- Extend the generic backend suite by one selected-snapshot method and update existing Milestone 1/aircraft backend-count guards from 245 to 246; preserve historical pass records. Static formatting, scoped Ruff correctness/import checks, Python 3.10 AST parsing, shell syntax and whitespace inspection are recorded separately from runtime acceptance in test-results/2026-12-13-flight-viewer-static.md.
- Traceability: VIS-001–004, SCP-008/012/013/014/016/022/023, ENV-001, RL-006/009, NUM-002/003/004, BKE-001, VAL-009, TST-372–375. All runtime acceptance remains Pending user execution. No tests, browser/server, project imports, training, inference or numerical simulation were run by the assistant.

## CHG-071: Reconcile user-run policy evaluation and short continuation

- Archive the three matched 299-step seed-100 rollout reports and both Passed baseline gates. Checkpoint and exported-policy summary metrics agree: reward 0.537096 versus zero baseline 0.300131, joint tolerance fraction 0.294314 versus 0.070234, no recorded simulation/observation faults or altitude-limit terminations.
- Record two user-run one-update continuations from model_299, each with finite iteration-300 scalar logs, model_300 and a fresh policy export. Read copied events using TensorBoard only; do not load policies/checkpoints or execute project code.
- Mark the corresponding TST-358/363 CUDA workflow portions and TST-371 packaging/inference retry Passed. Keep exact per-action/parameter/counter assertions, full clean regression/source guard and wider tracking/generalization acceptance distinct. No earlier Failed guard is reclassified.
- Traceability: SCP-013/016/021–023, RL-001/006/007/009, APP-010, VAL-003/005/006/009, ARC-012, TST-358/363/371. Documentation/evidence only; the assistant ran no tests, simulation, inference, continuation, benchmark or comparison script. See test-results/2026-12-13-policy-acceptance.md.

## CHG-070: Repair package metadata after license-file renaming

- Align `packages/jsblab/pyproject.toml` license-file entries with the current `LICENSE.jsblab` and `NOTICE.jsblab` filenames. Keep `LICENSE.isaaclab` included, preserve upstream attribution and license contents, and update active provenance references and the notice's internal filename.
- The user-reported checkpoint inference command failed during package metadata generation before inference started because `LICENSE.mjlab` no longer existed. No policy or training failure is inferred.
- Traceability: SCP-008/009/016/023, ARC-012, TST-371. Packaging and checkpoint inference retry are Pending user execution. No build, dependency sync, test, inference or continuation was run by the assistant; dependency requirements and lockfile are unchanged.

## CHG-069: Record completed Milestone 2 CUDA training artifacts

- Record the user's completed run and read-only evidence: scalar iterations 0–299, final `model_299.pt` and `exported/policy.pt`, last-ten reward 154.7390 and episode length 299. Archive configuration, metadata, scalar summary and file listing without copying checkpoint/event binaries. Preserve that this run began before the later source-formatting commit.
- Mark the training phase completed while keeping TST-358/363 held-out checkpoint/export/baseline evaluation, fault checks, tracking criteria and continuation Pending user execution. File presence is not a checkpoint-load or policy-quality pass.
- Traceability: SCP-006/010/011/013, RL-001/006/007/009, VAL-005/006/009, TST-358/363. The assistant parsed copied event data only; no tests, project imports, simulation, inference, benchmarks or continuation were run. No runtime source, dependency or training-process change.

## CHG-068: Add Ruff as a workspace development dependency

- Add Ruff to the virtual root's `dev` dependency group so both workspace members can use the same formatter and linter. Follow the development-group placement in the adjacent `../mjlab/pyproject.toml`. The workspace declaration leaves the tool's version open because the existing formatter and lint commands require no additional version constraint.
- Lock Ruff 0.16.1 from cached registry metadata. Preserve all earlier lock entries and both member dependency declarations. Document the workspace commands in the environment guide.
- Traceability: SCP-009/016, ARC-012, TST-002/110/370. TST-370 Passed. The lock check succeeded offline, and a temporary dev-only environment installed and reported Ruff 0.16.1. No project tests, lint fixes, or formatting were run.

## CHG-085: Load shared aircraft visual resources at Viser startup

- Add per-aircraft resource XML and relative path resolution, with a public descriptor reader and compatibility for raw external JSBSim roots. The C172P and C172R catalog entries select descriptors. Preserve the existing backend dynamics reader and physical source identity.
- Copy the local FlightGear C172P `Models/` tree and principal Blender source with license and upstream attribution. Use the AC3D source in the descriptor. Based on the user's clarification, convert inside the Python viewer using packaged assimp-py and trimesh with Pillow, and accept existing binary GLTF directly.
- Attach the static visual to the existing FRD aircraft frame. The mesh origin is defined in the fixed datum and translated by the selected current CG. Use configured source-node exclusions to select a static configuration. Reference the ProjectAirSim resource/visual schema and Assimp rendering code and reuse the local mjlab scene/model-loading lifecycle. Future cross-simulator rendering can consume the descriptor's resolved source paths.
- Traceability: SCP-007/008/011/012/014/022/023, ARC-011, NUM-002/003, VIS-013/014, TST-398. The copied source inventory and lock were inspected. User-run conversion, browser alignment, and regression are Pending user execution.
- Asset inspection found 658 files (about 170 MiB) in the copied `Models/` tree. A recursive comparison to the user's local checkout found no differing entries. Scoped Ruff format and lint passed for 11 Python files (EXE002 excluded because the mounted filesystem presents the source files as executable), both updated shell scripts parsed, and `uv lock --check --offline` succeeded. These are static checks. No runtime conversion, simulation or viewer tests for the final implementation were run.

## CHG-086: Share the visual resource interface across aircraft profiles

- Move registered aircraft resource selection from the piston-specific entity configuration into the common `AircraftEntityCfg`. The piston profile inherits it for both dynamics and visuals. Follow the adjacent mjlab entity model selection convention in `src/mjlab/entity/entity.py` while preserving the existing jsblab catalog and `play` entry point.
- Add a fixture catalog containing the SGS glider with temporary OBJ geometry to exercise common resource selection and conversion independently of the piston profile. Document how future registered aircraft tasks use the same playback workflow.
- Remove the copied C172P `dev/blender/c172-common.blend` at the user's request. The source file was compared with the original local checkout before removal. The runtime descriptor uses `Models/c172-common.ac`; the Blender source remains available upstream. Update the provenance record.
- The final C172P visual subset contains the AC3D mesh and 15 PNGs (about 17 MiB), including all nine textures referenced by the mesh. These files match the local upstream checkout. The asset guide records the source revision and propeller credits alongside the upstream `C172P-LICENSE`. The empty `README.flightmodel.c172p` was removed.
- Traceability: SCP-022/023, VIS-015, TST-399. Scoped Ruff formatting and lint (EXE002 excluded for the mounted executable file modes), shell syntax and diff whitespace checks completed. Runtime acceptance is Pending user execution.

## CHG-087: Document the C172P Viser preview command

- Format the root README's CPU preview as a multiline Bash command and explain how to start playback. VIS-001/004, TST-400.

## CHG-088: Document trained policy playback in Viser

- Add C172P checkpoint and TorchScript playback examples to the root README using the Milestone 2 run directory. VIS-001, TST-401.

## CHG-089: Record user acceptance of the Viser aircraft model

- VIS-013–015, TST-398/399 Passed. The user confirmed 3D model acceptance. The local report at `outputs/flight-viewer/cpu.0V7E1W/` identifies commit `23ddd20` and records all checks Passed. The six suites ran 15 backend, 7 visual, 12 viewer, 8 panel, 7 display and 7 spatial tests. Headless playback and the source guard also Passed.
- Installed versions include Torch 2.14.1, assimp-py 1.1.0, trimesh 5.2.5 and Viser 1.1.1. This evidence predates the trim changes.

## CHG-090: Solve batched straight and level flight during initialization

- TRM-001/002, FDM-007, BKE-008/026, TST-402/403. Reuse the JSBSim trim axes and evaluate them with the Torch runtime's stage preparation and rigid-body derivatives. Use bounded batched least squares for a common throttle, trim commands, angles and individual shaft speeds. Include moving-CG vertical velocity, fuel delivery and sampled history. See [the adaptation rationale](29-level-trim.md#reference-and-adaptation).
- TRM-003, SCP-022/023, ENV-016, TST-403. Register a separate C172P example with the shared task factory. Restore solved state and controls on indexed reset and record trim diagnostics in training and playback. The user-run aircraft suite now covers 32 methods. Runtime checks are Pending user execution.
- Trimmed runtime snapshots require the matching reset state and default commands before restore. The existing untrimmed format remains supported. Scoped Ruff lint with EXE002 excluded reported two pre-existing findings on the local timestamp in `scripts/train.py` (DTZ005) and the component-list exception in `models/assembly.py` (TRY004).

## CHG-091: Explain fixed-wing flight episodes in the root README

- ENV-001/005–008/016/017, TRM-003, TST-404. Describe the fixed-wing control objective, three airborne C172P starts, separate initial and target altitudes, deviation metrics and per-row reset behavior. Include an example starting 200 ft below the target.

## CHG-092: Record CPU regression results for level trim and editable aircraft

- TRM-001–003, FDM-007/008/009, TST-395/402/403. User-run evidence in `outputs/piston-aircraft/cpu.1hWzyp/` records 32 aircraft tests, including five trim cases, and 246 backend tests Passed on CPU with Python 3.10.12 and Torch 2.14.1+cu130.
- The run used the working tree based on `23ddd20`. The source guard Passed and the recorded hashes match the files prepared for commit. Trim playback report review remains Pending user execution.

## CHG-093: Display parallel flights and sample recovery starts

- VIS-016, SCP-022/023, TST-405/407. Extend Viser with bounded, labeled Attitude slots, native Trajectory positions, selected-only display and shared GLB instances. Keep plots and trail tied to the selected row. Document the CLI and viewer controls.
- ENV-018, TRM-003, TST-406/407. Add a shared reset event and register `Jsblab-Heading-Random-C172P` with separate experiment `c172p_track_random`. Existing tasks keep their reset distributions. Include the reset checks in the viewer CPU script and explain the training choices in the README.
- Runtime and browser checks are Pending user execution. Earlier visual and trim evidence covers earlier revisions only.

## CHG-094: Keep aircraft and camera positions stable on selection

- VIS-017, TST-408. Separate display slots from the selected environment in Viser. Emphasize its label, preserve the current camera and bind instruments and trail to its own episode. Document selection when the batch exceeds the display limit.
- Runtime and browser checks are Pending user execution.

## CHG-095: Simplify the Viser playback layout

- VIS-018, TST-409. Remove the independent 2D and 3D charts and the four telemetry tabs from active playback. Keep the scene, playback controls and fault status. Capture the selected flight snapshot on session summary.
- Update the viewer guide and README. Exercise the retained widgets and plots in a standalone fixture. Runtime and browser checks are Pending user execution.

## CHG-096: Online signal analysis for Viser play

- VIS-019/020, SCP-022/023, TST-410–412. Add the selected-environment signal history, task label configuration, basic-control metadata and a loopback workspace for 3D, live charts and split view. Preserve the standalone Viser layout and headless execution.
- Document the sources, online-only scope, usage and user-run checks. Include the page assets in the source manifest and extend the viewer and service fixtures. CPU and browser checks are Pending user execution.

## CHG-097: Use the existing Viser page for English live analysis

- VIS-021, TST-411/413. Replace the separate HTTP service and browser polling with embedded GUI content and bounded updates on the existing Viser connection. Use English throughout. Add a draggable and keyboard-adjustable divider, retained across view changes.
- Update the README, viewer guide, integration fixtures and acceptance instructions. CPU and browser checks are Pending user execution.

## CHG-098: Keep the jsblab header fixed across viewer modes

- VIS-022, TST-414. Keep navigation full width, move the divider below it,
  and align chart sizing and pointer input with the two content panes.
  Document the interaction and browser review. Pending user execution.

## CHG-099: Compare task targets with feedback

- VIS-023, SCP-022, TST-415. Add optional chart references to the shared
  viewer configuration. Configure altitude and ground track in basic
  control. Keep original groups, expand related search results and show
  cursor errors without duplicating data. Update the guides and viewer
  checks. CPU and browser review are Pending user execution.

## CHG-100: Identify target reference frames

- VIS-024, TST-416. Clarify altitude and ground track in the shared
  basic-control labels, command field descriptions and guide. Update
  comparison references and tests. Wrap long signal names in both views.
  CPU and browser checks are Pending user execution.

## CHG-101: Label RL signal groups

- VIS-025, TST-417. Prefix Targets and Observations with RL in the browser
  and viewer guide. Keep configuration paths unchanged. Pending user execution.

## CHG-102: Identify all RL signal groups

- VIS-026, TST-418. Extend the display prefix to action, reward and metric
  groups. Add an exact RL filter and document the distinction between task
  and simulator signals. Browser review is Pending user execution.

## CHG-103: Separate training and play horizons and slide live history

- ENV-019, VIS-027, TST-419/420. Update registration, environment, reward
  logging, VecEnv, train/play, viewer analysis and guides. Preserve explicit
  matched horizons in the Milestone 2 script. Add CPU and browser checks for
  independent termination, continuous playback and reset markers.
  Pending user execution.

## CHG-104: Explain Actual RT with host timings

- VIS-028, TST-421. Reset rate counters when resuming and report host time
  per batch by phase in Timing and the session report. Document the CPU
  comparison and its limits. Pending user execution.

## CHG-105: Document each registered flight task

- SCP-024, TST-422. Update collaboration and task authoring rules, add the
  template, index, four guides and navigation links. Document training
  termination, reset and run stopping conditions separately. Manual source
  review Passed. Examples were not executed.

## CHG-106: Configure termination independently for each task and mode

- ENV-020, SCP-024, TST-423. Build separate train and play configurations
  with the copied mjlab registration interface. Keep continuous play as
  the default and make height limits independently configurable. Update
  task authoring rules, guides, template, README and CPU reset checks.
  Manual documentation comparison complete. Runtime Pending user execution.

## CHG-107: Add reusable cruise control and closed-loop tracking reports

- ENV-021–023, SCP-022–024, TST-424–427. Extend named actions and reset events,
  basic-control terms and registration with a new trimmed cruise example.
  Add bounded tracking statistics, terminal-aware recording and optional
  post-training evaluation. Document the task, interface, measurement
  conventions, reuse and CPU/CUDA procedures in [contract 30](30-cruise-control.md).
  Keep previous tasks and checkpoints compatible. Runtime checks and
  control quality are Pending user execution.
- 2026-12-22. Record the user's completed 300-update, 2,048-environment
  Cruise run using the existing TensorBoard logs and exported artifact.
  TST-427 training evidence is available. The subsequent user-run export
  evaluation records 100% height and speed tolerance coverage, 4.57%
  joint coverage and persistent turning. Sustained joint tracking is Failed
  for seed 100. Matched baseline, checkpoint and held-out seed comparisons
  remain Pending user execution. See [the evidence record](30-cruise-control.md#exported-policy-evaluation-2026-12-22).

## CHG-108: Profile batched physics and reduce repeated table and rotation work

- 2026-12-21. PRF-001/002, VIS-029, SCP-022/023, TST-428–432.
- Add finite per-simulation capture, nested exclusive phase timing, dynamic
  component labels, PyTorch trace annotations and CPU/CUDA timing modes.
  Use the existing Viser action queue and export the same breakdown in
  headless and interactive play. Document reuse, usage and sampling costs.
- Use the user's CPU measurements to group independent XML table lookups,
  validate external inputs once and reuse stage-local rotation matrices.
  Preserve RK4 timing, model identities and per-point wind sampling.
- Record the [CPU captures and verification procedure](31-physics-profiling.md).
  TST-430 Passed for the initial CPU diagnosis and grouped lookup comparison.
  Additional checks remain tracked in the test ledger.

## CHG-109: Share held control transforms and stage-local physical quantities

- 2026-12-21. PRF-002–004, NUM-002/003/004/010, BKE-030/031, TST-432–435.
- Use the user's second capture to prioritize fuel mass, air data and
  propeller curves. Reuse current CG offsets for inertia rates, group
  row-local finite checks, pack Mach corrections and compute sampled angle
  of attack directly from relative flow. Evaluate pure control transforms
  once per held command. Preserve all state-dependent RK evaluations.
- Group quaternion products and share the stage attitude matrix with
  rigid-body dynamics. Record its own timing and document the installed
  MuJoCo Warp reference and differences in [contract 31](31-physics-profiling.md).
- Extend CPU checks and align both full backend count guards with the
  256 methods in source. TST-433 Pending user execution. User-run short CPU
  profiles TST-432/434/435 Passed. The final 198.61 ms mean excludes viewer
  work and does not establish sustained real-time playback.

## CHG-110: Compile reusable physics regions before playback

- 2026-12-22. PRF-005, VIS-030, SCP-022/023, TST-436–438.
- Reuse the existing batched kernels under optional TorchInductor dispatch.
  Keep Python scheduling, captures, resets and snapshot formats unchanged.
  Warm up on isolated state before launching Viser. Export compiler metadata
  and attribute nested table and propeller work to the compiled parent.
- Record the [MuJoCo Warp comparison, compiler design and CPU evidence](31-physics-profiling.md#compiled-physics).
  The user-run headless profile passed TST-437. Track numerical replay
  and Viser separately in the test ledger.

## CHG-111: Fuse XML aerodynamic and propulsion graphs and add CUDA training execution modes

- 2026-12-22. PRF-006/007, VIS-031, SCP-022/023, TST-439–442.
- Compile the existing XML-derived expression topology with stable lookup
  keys, property assembly and force/moment reduction. Fuse air data and
  atmosphere, vectorize multi-point wind and rotor flow, and combine
  propulsion loads and validated rigid-body dynamics. Preserve sampling
  schedules and reset/fault contracts.
- Connect regional compilation to per-rank PPO warmup and exported-policy
  play. Adapt the adjacent mjlab CUDA graph capture lifecycle to private
  fixed-address PyTorch buffers and experimental replay at the control
  step boundary. Record mode and warmup metadata.
- Add unified CPU/CUDA verification, covering numerical agreement,
  graph replay and 2,048-row training throughput. See
  [contract 31](31-physics-profiling.md#fused-model-evaluation-and-cuda-graph-execution).
  [User-run acceptance](31-physics-profiling.md#unified-acceptance-results-2026-12-22)
  in `outputs/physics-optimization/all.R921pm/` passed TST-439–442.
  CPU mean is 101.53 ms. CUDA graph mean is 18.99 ms for 2,048 rows.
  Aggregate short-run Cruise training throughput is 39,073 env steps/s,
  10.17 times the matched eager run.

## CHG-112: Select the physics execution mode automatically at startup

- 2026-12-22. PRF-008, VIS-032, SCP-022/023, TST-443/444.
- Follow the adjacent mjlab startup graph-selection lifecycle. Add the
  public auto configuration API, CUDA/compiled/eager candidate order,
  isolated fallback and strict explicit overrides. Keep graph and
  compiler selection independent of the aircraft or task ID.
- Default train and play to auto. Record requested and effective
  modes, fallback reasons and total startup time. Keep old eager
  regression workloads explicit and add default-mode acceptance.
- [Unified acceptance](31-physics-profiling.md#automatic-physics-mode-selection)
  in `outputs/physics-optimization/all.nN5qsY/` Passed TST-443/444.
  Auto selects compiled on CPU and CUDA graph on CUDA, with mean
  physics times of 99.95 and 18.63 ms respectively. The auto CUDA
  training throughput is 38,307 environment steps/s at batch 2,048.
  The CHG-111 performance and correctness evidence remains unchanged.

## CHG-113: Link task guides from the README

- 2026-12-22. SCP-024, TST-445.
- Link each registered task to its individual guide. Keep the shared
  usage workflow in the documentation and the detailed training,
  checkpoint playback and continuation examples in their owning guides.
  Redirect references to the previous README sections. TST-445 Passed
  static documentation review of the task links and moved commands.

## CHG-114: Start Milestone 3 with shared flight policies and basic control

- 2026-12-22. CTL-001–007, SCP-022/023/024, ENV-001/002/003/007/009/011,
  RL-001/006, TST-446–453. Establish the user-selected P0–P5 order in contract 32.
- Extend the existing mjlab-style registry and play policy callable with a
  configurable cascaded feedback baseline and shared exported-policy loader;
  retain the existing ActionManager, named actions, VecEnv and simulation schedule.
- Reuse tracking statistics and RecorderManager to configure arbitrary tracking
  channels and termination counts. Preserve legacy Heading/Cruise report fields
  and add a matched reporting mode to the existing comparison tool.
- Add the shared pitch/heading/TAS task factory, command sampler, observation
  builder, reward and flight-envelope termination, plus the C172P task
  registration, baseline configuration and task guide. Add a joint tracking
  reward for this new task. Keep existing task IDs and numerical definitions.
- Reference paths and rationales are in [contract 32](32-hierarchical-flight-control.md).
  The mjlab PD actuator targets joint effort; the existing backend sampled PID
  uses explicit integral/derivative memory. The stateless flight baseline uses
  measured body-rate damping and aircraft control directions instead. It reuses
  the original action and policy lifecycle and introduces no dependency.
- P0 interface and P1 initial task checks TST-446–449 are Pending user execution.
  P1 quality tests TST-450 are Pending user execution after full training.
  CTL-004–007 and TST-451–453 are Planned. No tests, simulation, inference,
  training or numerical verification were executed by the assistant.
- Scoped Ruff formatting and static lint completed. The lint invocation ignored
  EXE002 because the mounted workspace presents Python files as executable;
  all other enabled checks passed. Runtime acceptance remains pending.

## CHG-115: Condition basic flight control training from user-run evidence

- 2026-12-23. CTL-001–003, ENV-001/002/003/004/005, RL-001/006, SCP-022/023/024,
  TST-446–450/454–456. Read the user-run CPU and CUDA artifacts in
  `outputs/milestone3/cpu.eM72Te/` and `outputs/milestone3/cuda.ualgCm/`.
- All 22 CPU tests and the CUDA two-update training/export/rollout comparison
  Passed the CHG-114 smoke gates. Classical Control achieved 94.29% joint
  tracking, 16/16 sustained holds and zero terminations; two-update PPO
  achieved 1.35%, zero sustained holds and 28 envelope terminations. Both
  were fault-free. [Evidence](32-hierarchical-flight-control.md#user-run-p0p1-smoke-evidence-2026-12-23-chg-114).
- Inspect the installed rsl-rl 6.1.0 public model normalization and PPO update
  lifecycle. Seed empirical actor/critic moments with the configured physical
  priors before fresh training only; preserve the shared VecEnv observation
  interface and saved normalizer state. The initial raw action-rate reward
  was unusually large in the existing smoke log.
- Reuse the mjlab-derived VecEnv clipping and termination/action-rate reward
  terms. Configure conservative exploration and one-shot envelope penalties.
  Share joint tracking and envelope terms between Control and the new
  Cruise-Joint task. Preserve old Cruise configuration/checkpoint identity.
- Update task guides, registration, matched comparison and user-run CPU/CUDA
  smoke and separate full P1 acceptance modes. Record the new test IDs and
  proposed 80% quality gates. No new dependencies.
- TST-446–449 Passed for the preceding CHG-114 snapshot. TST-450 and
  TST-454–456 Pending user execution on CHG-115. No simulation, inference,
  training or executable verification was performed by the assistant.
- Scoped Ruff formatting/lint and shell syntax review completed. Lint
  excludes the mounted-file EXE002 warning and the pre-existing optional
  ONNX export exception handler (BLE001).

## CHG-116: Record P0/P1 acceptance from complete user-run evidence

- 2026-12-23. CTL-001–003, VAL-005/006/009, TST-450/454–456. All four user-run
  modes of `verify_milestone3.sh` completed. CPU 25 methods Passed, both CUDA
  smoke comparisons Passed and all six full P1 quality comparisons Passed.
- Both full runs completed 300 PPO updates (14,745,600 transitions per task)
  and exported their policies. Control averaged 93.08% joint coverage and
  46/48 sustained rows; Cruise-Joint averaged 98.87% and 48/48. No task
  terminations or physics/observation faults in the full evaluations.
- P1 Passed under the declared still-air C172P task envelopes. The classical
  baseline comparison identifies remaining tracking and action-smoothness
  differences. P2 command-transition and hierarchical tracking acceptance is
  Planned. The original Cruise failure under contract 30 remains historical.
- Archive [evidence and policy paths](test-results/2026-12-23-milestone3-p1-acceptance.md)
  and update the requirement, acceptance and implementation ledgers. This
  change is documentation only. No assistant training, inference, simulation
  or test execution.
