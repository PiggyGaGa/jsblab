# jsbsim_torch

独立 PyTorch 批量仿真后端。优先实现并行训练及首批机型所需的物理能力，不依赖 jsblab、rsl-rl 或 Gymnasium。

当前版本 1.3.3，与移植基线 JSBSim v1.3.3 一致；完整上游提交及核查信息见 pyproject.toml 的 upstream 元数据和 [基线记录](../../requirements/11-jsbsim-baseline.md)。目前只有包入口，版本号不代表全部 JSBSim 功能已经支持。

`src/jsbsim_torch/` 放后端模块与包内物理资产，`tests/` 放行为验证，`tools/` 放离线参考与性能工具。目前有最小 __init__.py 和目录说明，已通过 uv_build 完成可编辑构建/安装；尚无物理功能，导入检查待用户执行。

发行名为 `jsbsim-torch`，导入名为 `jsbsim_torch`。统一使用根 uv workspace；环境规则见 [environment.md](../../docs/environment.md)。未来程序通过 `uv run --locked --package jsbsim-torch <实际入口>` 执行。

功能需求见 [10-jsbsim-torch.md](../../requirements/10-jsbsim-torch.md)，放置规则见 [docs](../../docs/README.md)。关联 SCP-014/015、BKE-001～010、ARC-009/011；TST-207～209，未来 TST-101～104/109。
