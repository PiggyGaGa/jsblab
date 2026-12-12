# 同仓双包

- [jsbsim_torch](jsbsim_torch/README.md)：批量飞行动力学后端，L0～L2，可独立使用。
- [jsblab](jsblab/README.md)：任务环境和 rsl-rl 集成，L3～L5，依赖后端公开接口。

两个成员使用 uv_build 和根 uv workspace。后端 51 项模块测试已由用户运行通过（CHG-016），训练包仍为骨架。边界见 [通用契约](../requirements/13-generic-backend.md)，环境见 [environment.md](../docs/environment.md)，目录见 [docs](../docs/README.md)。

关联：SCP-014、ARC-009/011；TST-207/209，未来 TST-109。
