# 本地第三方参考

用户已准备以下源码 checkout，供设计、移植和离线对照阅读；它们不属于 uv workspace 成员，不通过 PYTHONPATH 或私有路径导入，不自动增加为训练运行依赖。

| 目录 | 来源 | 记录 |
| --- | --- | --- |
| jsbsim/ | https://github.com/JSBSim-Team/jsbsim.git | 本轮读取时 HEAD 7a99f438711842fc86231ab6e3be37e184359b73，CMake 标识 1.3.4.dev1；正式移植基线仍为仓库已有的 v1.3.3 tag。 |
| jsbgym/ | https://github.com/sryu1/jsbgym.git | 本轮读取时 HEAD 80adc75514ac2cf2d7120cc436a1cbfa49ba0bc8，项目版本 0.4.3；首批任务语义参考。 |

两个 checkout 读取时均无工作区修改，本轮没有改变其文件、分支、tag 或远程地址。正式 JSBSim 基线文件可用 `git -C thirdparty/jsbsim show v1.3.3:<仓库内路径>` 读取，不需要切换用户工作区。未来导出参考快照/运行工具时显式校验来源，不能误把开发 HEAD 当正式版本。

Git 跟踪本说明与 requirements 中的来源/提交记录；根 .gitignore 忽略这两个本地克隆目录。不把嵌套仓库作为 gitlink 提交，也不引入 Git submodule；忽略规则不会删除或改动已有克隆。另一台机器使用参考源码时按本说明的来源和固定提交准备本地 checkout。

jsbgym 使用 Gymnasium，但本项目当前只借鉴其任务语义，实际训练仍接 rsl-rl，不导入 jsbgym 的注册、渲染或单实例执行层。不因源码已克隆而声称测试通过。

完整基线及任务契约见 [JSBSim 基线](../requirements/11-jsbsim-baseline.md)和[首批任务](../requirements/12-first-aircraft-and-tasks.md)。关联 BKE-012、TST-214/215，记录 CHG-011。
