# 通用模块的原生 JSBSim 离线对照

For the current staged user-run CUDA/native procedure, see [workflow 20](20-cuda-native-verification.md), CHG-029 / TST-226/312/313/333/334. The historical records below remain unchanged; current implementation/verification status is maintained in [implementation-status.md](implementation-status.md).

状态：**用户已回传 64 项全部通过（3.408 s），包含新增配置/校验器测试及原有回归；原生构建/导出/数值比较仍待执行证据。** 关联 CHG-017/018、SCP-002/006/010/011/020、VAL-002。证据见 [结果与原始输出](test-results/2026-12-12-generic-backend-64-tests.md)，不把单元测试通过视为原生等价通过。

## 1. 目的与边界

通用后端已有解析回归，下一步建立原生模块数值证据。直接使用正式基线的 C++ 公共接口生成离线 JSON，再用同一份输入比较 Torch；不加载飞机、不运行整机轨迹、不安装原生 Python 绑定，也不把原生模拟器接入训练热路径。

| 能力 | 原生接口 | Torch 对应 | 对照条件 |
| --- | --- | --- | --- |
| 姿态 | FGQuaternion 构造、GetTInv、GetQDot | from_euler/to_matrix/quaternion_derivative | wxyz，主动 body→NED，角速度 rad/s；旋转差使用符号不敏感的四元数相对角。 |
| 查表 | FGTable::GetValue | Table1D/Table2D | 同一网格、查询、数值，覆盖节点、插值及端点夹紧。 |
| 函数 | FGFunction + 原生属性管理器/XML 解析器 | FunctionGraph | 导出实际 XML、属性输入和原生输出；当前有限定义域的 product/sum/sqrt/sin/quotient 组合。 |
| 大气 | FGStandardAtmosphere 标准温度/压力/密度，干默认音速 | StandardAtmosphere(profile="jsbsim") | 输入几何高度，保留原生位势高度层结及常数，显式转换 SI；不比较湿度/温度偏差。 |
| 加速度 | FGAccelerations::InitializeDerivatives/GetUVWdot/GetPQRdot | rigid_body.derivative | 相同完整惯量、质量、体轴速度/角速度、力/力矩、姿态和重力；地球角速度为零、接触列表为空。 |

当前导出 5 个姿态、7 个一维表查询、6 个二维表查询、3 个函数输入、13 个大气高度、3 个刚体输入。比较器输出 12 项指标；这不是整机、原生传播积分器、接触、推进、FCS 或全球地球模型验收。

## 2. 显式大气配置

- 默认 `profile="isa"` 保留此前通用 ISA 参数和行为，不因数值对照更改默认模型。
- 新增 `profile="jsbsim"` 使用当前移植基线 v1.3.3 的英制温度/高度节点、海平面压力 2116.228 psf 和气体常数定义 `8.31432/0.0289645` 转为 SI；固定的是参考数据来源，不引入软件版本适配分支。
- 原生温度节点包含 Rankine 411.57/487.17 等实际数据，不能用源码中旧注释值替换；位势高度节点也保留原生小数。
- psf→Pa 使用本项目物理单位因子 `LBF_TO_N/FT_TO_M²`，不是原生显示/输入工具的近似 `psftopa=47.88`；密度、音速、加速度、力和惯量均按字段实际单位转换。默认 ISA 海平面 101325 Pa 与原生英制值换算后的 SI 压力存在明确差异，不通过调大容差隐藏。
- 两种 profile 都保留几何高度 -500～80000 m 的声明范围，包线外返回无效标记和 NaN。当前原生对照调用独立 StandardAtmosphere 的显式 profile，Simulation.refresh 的默认 ISA 不自动改变。

来源：只读本地 v1.3.3 的 FGAtmosphere.h、FGStandardAtmosphere.cpp/.h、FGJSBBase.h。复用已有分层计算和 Torch 求值，仅替换显式基线数据；非通用发动机或机型参数。

## 3. 工具与出处

- `tools/export_reference.py`：标准库 subprocess/tarfile/tempfile/hashlib/JSON，检查本地 v1.3.3 tag 是否解析为正式完整提交，再用 git archive 导出该提交。不会切换或修改第三方 checkout，未提交的第三方工作区内容不会进入参考。
- 每次使用全新的 outputs 下构建目录，保留日志和产物，不复用可能来自其他 HEAD 的库，不自动清理用户文件。
- `tools/native_reference/CMakeLists.txt`：复用原生 libJSBSim，关闭文档/Python/Julia/Matlab、CxxTest 发现，只构建参考导出可执行程序。没有下载步骤或新增 Python 依赖。
- `tools/native_reference/export.cpp`：调用上述原生公共类；只负责配置通用输入与序列化，不复制 Torch 方程来伪造参考。原生 executive 仅用于提供模块/属性管理器，没有 LoadModel、RunIC 或整机调度。
- JSON 保存基线 repository/version/tag/commit、原生版本/编译器、物理假设、所有输入和原生输出；Python 导出工具补充源码 archive、参考工具和可执行文件 SHA-256、生成时间及构建日志位置。
- `jsbsim_torch.validation.reference`：独立加载/校验/比较，不能由物理 step 或包导入隐式执行。报告包含数据 SHA-256、实际后端 Python 源码摘要、Python/Torch/device/dtype/平台/CUDA/硬件、各指标误差和失败位置。数据 SHA 及声明元数据用于追踪，不替代对数据实际生产过程的审阅。

数据格式 v1 要求所有模块非空、拓扑/字段/形状完整、数值有限、基线和物理假设一致。未知模块、缺失出处、非单位参考四元数或非标准 JSON NaN/Inf 均拒绝；不能靠空数据或跳过用例得到通过。

## 4. 用户执行命令

所有命令从仓库根目录执行。测试和构建尚未由助手执行；请按阶段选择运行。

以下单元测试已由用户运行：原 51 项加新增 13 项，共 64 项通过；命令保留用于后续变更回归。下一步尚待用户执行的是后面的原生数据生成和比较。

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

也可分开选择新增模块：

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_atmosphere_profiles.py -v
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_reference_validation.py -v
```

默认 CPU。已有测试支持环境变量 JSBSIM_TORCH_TEST_DEVICE；上述单元测试不编译/执行原生程序。预计数秒至数十秒、CPU 内存小于约 1 GB，未实测。校验器测试中的数据明确为合成格式样例，不能作为原生数值证据。

原生数据生成需要本机 Git、CMake >=3.18、C/C++17 编译器；使用上游自带依赖，不安装 Python JSBSim。默认并行构建 2 个任务：

```sh
uv run --locked --package jsbsim-torch packages/jsbsim_torch/tools/export_reference.py --source thirdparty/jsbsim --jobs 2 --output outputs/native-reference/jsbsim-1.3.3.json
```

首次构建预计数分钟至十余分钟、CPU 内存约 1～3 GB、磁盘约数百 MB 至 1 GB，均未测量，取决于工具链；不需要 GPU。脚本打印实际构建目录和 build.log，产物留在 outputs/native-reference/builds。导出失败返回非零，不将半写 JSON 发布成新基线；可能保留原有成功文件，务必按当前命令成功状态判断。

成功生成后，CPU float64 对照：

```sh
uv run --locked --package jsbsim-torch -m jsbsim_torch.validation.reference outputs/native-reference/jsbsim-1.3.3.json --device cpu --dtype float64 --output outputs/native-reference/comparison-cpu-f64.json
```

同一数据可用 `--dtype float32` 或 `--device cuda:0` 单独比较并使用不同输出文件。对照预计数秒至几十秒；CUDA 上下文可能约 1～2 GB，未测量。没有可用 CUDA 时报告失败，不静默退回 CPU。

## 5. 指标、容差和状态

- 常规 float64 对照默认绝对/相对容差均 2e-11；float32 均 3e-6。
- 相对旋转角用绝对容差、相对容差零；不以四元数逐分量误差作为旋转距离。
- 大气各字段 float64 使用绝对 2e-9（各自 SI 单位）、相对 5e-10；float32 使用绝对 3e-5、相对 2e-5。这些为待用户运行的回归门槛，不代表已经完成全面包线验证。
- 报告每项最大绝对误差、非零参考值最大相对误差、超差/非有限数量及前八个失败扁平索引；非有限量不会被计为通过。报告整体 passed 仅在全部指标通过时为 true；退出码 0 表示本次比较通过，错误/不匹配返回非零。
- 格式校验、生成成功、数值通过三者分别记录。单元测试通过不等于原生工具构建成功；生成参考成功不等于 Torch 数值通过；数值通过不等于吞吐或全部 JSBSim 功能通过。

| 编号 | 需求 | 交付与状态 |
| --- | --- | --- |
| TST-311 | FDM-003、NUM-001/008、BKE-014 | 新 profile 常数、原生节点、默认保留、热力学恒等式及包线；4 项已由用户运行通过（CHG-018）。 |
| TST-312 | SCP-002/017/020、BKE-015 | 固定原生源码、无机型构建和数据出处；工具已编写，未构建/执行。 |
| TST-313 | NUM-001～004/010、FDM-001/003/009 子集、BKE-015、VAL-002 | 12 项原生/Torch 数值指标及可重复报告；代码已编写，尚无参考数据或通过结果。 |
| TST-314 | SCP-006/011、BKE-015 | 格式拒绝/错误基线/非有限值及比较失败处理；9 项已由用户运行通过（CHG-018），不构成原生数值证据。 |

新增需求 **BKE-015（P0）**：通用模块原生对照应与后端运行分离，原生数据可追溯到固定完整源码及生成工具，比较完整记录输入、物理假设、单位、实际环境、误差和失败原因；不得用解析自洽或合成格式样例代替原生证据。验证为 TST-312/313/314，关联人工审阅 TST-220。
