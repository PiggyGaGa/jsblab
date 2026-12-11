# jsblab

任务环境与训练集成包，依赖 jsbsim_torch 公开接口，通过薄适配层连接 rsl-rl，当前不适配 Gymnasium。

`src/jsblab/` 放 Scene/Entity、MDP、任务与训练入口，`tests/` 放环境和适配验证。目前有最小 __init__.py 和目录说明，已通过 uv_build 完成可编辑构建/安装；尚无训练入口，导入检查待用户执行。

通过 uv workspace 引用本地 `jsbsim-torch`，统一使用根环境；见 [environment.md](../../docs/environment.md)。未来程序经 `uv run --locked --package jsblab <实际入口>` 执行。

完整架构见 [09-software-architecture.md](../../requirements/09-software-architecture.md)，目录规则见 [docs](../../docs/README.md)。关联 SCP-013/014、ENV-001～012、RL-001～012、ARC-011；人工审阅 TST-209，未来 TST-103/105/106。
