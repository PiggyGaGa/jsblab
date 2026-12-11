# 同仓双包

- [jsbsim_torch](jsbsim_torch/README.md)：批量飞行动力学后端，L0～L2，可独立使用。
- [jsblab](jsblab/README.md)：任务环境和 rsl-rl 集成，L3～L5，依赖后端公开接口。

两个成员已配置 uv_build 并成功以可编辑方式安装，目前仅有最小包入口和目录说明，没有动力学或训练实现。统一使用根 uv workspace；导入检查和环境规则见 [environment.md](../docs/environment.md)，完整目录见 [docs](../docs/README.md)。

关联：SCP-014、ARC-009/011；TST-207/209，未来 TST-109。
