# 后续对照案例：C172 / JSBGym 任务资料

SCP-021 and DEC-028 select C172P for the Milestone 2 training and inference
demonstration. The technical details below document the earlier case review.
[Milestone contract](23-generic-milestone.md).

状态：此前按本地 JSBGym 整理的机型/任务参考资料。**最新 SCP-020/DEC-021 已明确先通用功能、暂不实现机型；本文件不再规定当前首发机型、任务或开发顺序。** 下文“首批”均指此前案例约定，保留供后续对照审阅，不将其动作数、观测数、频率、油箱或发动机写入通用后端。此前仅静态阅读，未验证源任务或整机轨迹。

## 1. 参考来源

| 参考 | 本地位置 / 来源 | 固定标识与作用 |
| --- | --- | --- |
| 飞行动力学 | thirdparty/jsbsim；JSBSim-Team/jsbsim | 正式基线 v1.3.3 / 66f7fafc07fe13e7ede9db20873030fed2881713，负责物理和模型定义。 |
| 任务语义 | thirdparty/jsbgym；[sryu1/jsbgym](https://github.com/sryu1/jsbgym) | 本地版本 0.4.3，HEAD 80adc75514ac2cf2d7120cc436a1cbfa49ba0bc8，负责机型选择、任务、动作、观测和奖励约定。 |

已读取 jsbgym 的 README、pyproject.toml、jsbgym/aircraft.py、tasks.py、properties.py、environment.py、simulation.py、rewards.py、assessors.py、utils.py、__init__.py 和 minimal_ic.xml。引用均指上述本地源码快照，不能用其他 fork 的同名类替代。

本地 JSBGym 是原版 Gym-JSBSim 的后续项目；其状态为 11 维，不沿用此前网上原版的 17 维定义。JSBGym 仅作任务语义参考，实际执行使用 jsbsim_torch + jsblab + rsl-rl。

本地 jsbsim 当前 checkout 为 7a99f438711842fc86231ab6e3be37e184359b73，其 CMake 版本为 1.3.4.dev1，**不是正式基线**。仓库已有 v1.3.3 tag，本轮通过 git show 读取该快照，未切换、重置或修改用户的第三方 checkout。详见 [基线记录](11-jsbsim-baseline.md)。

## 2. 首批范围

| 项目 | 采用约定 |
| --- | --- |
| 飞行器 | Cessna 172P，JSBGym 标识 C172，JSBSim 模型 c172p。 |
| 第一任务 | HeadingControlTask：维持初始高度与目标地面航迹角。 |
| 第二任务 | TurnHeadingControlTask：随机初始机头航向，转向随机目标地面航迹角，保持高度；复用第一任务物理模型。 |
| 奖励 | 首批 Shaping.STANDARD、positive_rewards=True；EXTRA/EXTRA_SEQUENTIAL 留待扩展。 |
| 动作层级 | 直接输出三舵面归一化指令，不输出高层姿态目标。 |
| 训练/显示 | rsl-rl PPO；对应上游 NoFG 任务范围，不启动 FlightGear 或绘图。 |
| 后续机型 | 本地 JSBGym 还列出其他机型，但不因存在配置就纳入首批物理移植。 |

对应上游任务标识为 C172-HeadingControlTask-Shaping.STANDARD-NoFG-v0 与 C172-TurnHeadingControlTask-Shaping.STANDARD-NoFG-v0，仅作语义和结果追踪。首个闭环先通过第一任务，再扩展随机转向任务。

C172 用作固定翼控制与数值基准；后续无人机机型仍按通用框架目标扩展。

## 3. 时钟、初态和控制

| 项目 | 参考值 / 行为 |
| --- | --- |
| 物理频率 | 60 Hz。 |
| 策略频率 | 5 Hz，保持动作推进 12 个物理子步。 |
| 标称回合 | 60 s，名义预算 ceil(60 × 5) = 300；实际扣步行为见第 6 节。 |
| 高度 | 5000 ft MSL；地形高度初始化为 1e-8 ft。 |
| 地理原点 | 经度 -2.3273°，大地纬度 51.3781°。 |
| 初始速度 | C172 cruise_speed_kts=120；参考实现用 1.6878 换算得到 u=202.536 ft/s，v=w=0。 |
| 初始角速度/爬升率 | p=q=r=0，roc=0。 |
| 固定航迹任务 | 初始机头航向与目标航迹角均为 270°。 |
| 随机转向任务 | 初始机头航向和目标航迹角分别在 [0°,360°] 均匀采样，每回合固定；用每环境独立随机流实现。 |
| 发动机/固定输入 | 设置发动机运行；throttle=0.8、mixture=0.8；不交给策略控制。 |
| 其他初态 | minimal_ic.xml 不补充姿态数值；其余从 JSBSim 1.3.3 初始化语义取得并记录，不能假设已经配平。 |

JSBGym 的初始化采用 run_ic 后设置发动机运行等控制，没有显式配平调用；首批对照不擅自换成配平后的新任务。离线配平可另作物理验证场景，与此任务分开标识。

## 4. 动作与观测契约

动作形状 [N,3]，顺序固定为 aileron-cmd-norm、elevator-cmd-norm、rudder-cmd-norm，范围均为 [-1,1]。实际左右副翼、升降舵及方向舵偏角由模型 FCS 映射，不能直接把归一化指令当作弧度。

参考任务的观测形状为 [N,11]，顺序与单位如下：

| 索引 | 参考字段 | 单位 |
| --- | --- | --- |
| 0 | position/h-sl-ft | ft |
| 1～2 | attitude/pitch-rad、attitude/roll-rad | rad |
| 3～5 | velocities/u-fps、v-fps、w-fps | ft/s，机体系 |
| 6～8 | velocities/p-rad_sec、q-rad_sec、r-rad_sec | rad/s，机体系 |
| 9 | error/altitude-error-ft | ft |
| 10 | error/track-error-deg | deg |

舵面实际位置、侧滑角和 steps_left 不在本地 JSBGym 的观测向量内；可以作为诊断或内部状态，不能无说明地增加到首批策略输入。首批 actor/critic 使用相同 11 维信息，观测噪声/额外域随机化默认关闭，转向任务自身的目标采样保留。

后端内部仍为 SI。对照任务的观测边界转换回上述单位和顺序，以便逐字段比较；训练归一化由显式配置管理。TensorDict 转换仅在 rsl-rl 边界。

## 5. 航迹误差与 STANDARD 奖励

任务名称中的 Heading 不能解释成只跟踪机头 yaw。航迹角来自地速：track = degrees(atan2(v_east,v_north)) mod 360；误差为 track-target，按参考 utils 归约到 (-180°,180°]。高度误差为当前 MSL 高度减目标高度。

默认正奖励为两个分量的均值：

```text
r_altitude = 150 / (abs(altitude_error_ft) + 150)
r_track    =   8 / (abs(track_error_deg) + 8)
reward     = (r_altitude + r_track) / 2
```

这两个分量是参考实现的每控制步奖励，不额外乘控制 dt，也不擅自增加空速、能耗、动作平滑或成功奖励。通用 RewardManager 应支持这种计时模式，而不是强制统一为奖励率积分。后续奖励变体需独立命名与评估。

## 6. 结束、重置与参考实现差异

参考源码用 steps_left<=0、abs(altitude_error_ft)>1000 或上一步 assessment reward<0 判断结束。默认正 STANDARD 奖励正常情况下不小于零，质量阈值不能被误解为额外正阈值。它将任务结束全部返回 terminated，truncated 恒为 False。

本地 JSBGym 的 observe_first_state 会调用 _update_custom_properties，初始化时已扣一次预算。因此标称 300 步首次观测后剩余 299，正常只需 299 次控制转移就结束，物理时长为 59.8 s。此结论来自静态阅读，尚未通过运行对照验证。

首批任务对照保留该有效预算及结束语义，不静默修正成新的 300 步任务。新环境可以在 reset 中一次性设置等效预算 299、episode_length_buf=0，之后只在真实 step 扣预算；get_observations 不扣步、不推进历史。rsl-rl 应公布实际 max_episode_length=299，并按该参考任务的有限回合终止处理，不自动把预算结束标为 time_outs 做 bootstrap。剩余时间未暴露给策略也是参考观测的既有约定。

将预算规范为完整 60 s/300 步、将时限改为 truncated 或暴露剩余时间，都属于另一个明确任务变体，需单独审阅，不能混写为本参考的逐步复现结果。

批量环境在结束当步保存末态/奖励/原因，然后只重置结束环境；这是 rsl-rl 训练需要的编排，参考仓库由调用者手动 reset。数值故障按实例记录并结束，是运行时诊断扩展，不能宣称上游同样处理。任务目标不在回合内自动重采样。

## 7. C172P 物理依赖闭包

正式来源均为本地 jsbsim 的 v1.3.3 快照；当前工作区的同名三个 XML 与 tag 没有差异，但这不能证明开发分支的 C++ 执行语义与基线相同。

| 来源 | 已识别的必要能力 | 关联 |
| --- | --- | --- |
| aircraft/c172p/c172p.xml | 度量、质量/惯量、质心、驾驶员点质量与两个油箱。实际燃料状态对质量/质心/惯量的必要影响纳入首批，不按“固定质量”静默省略。 | FDM-002/010 |
| 同一模型的 propulsion | engine/eng_io320.xml 活塞发动机及 engine/prop_75in2f.xml 定距螺旋桨；包含转速、推力、力矩、诱导速度及模型要求的偏心/非对称效应。 | FDM-005 |
| 同一模型的 flight_control | summer、clipto、aerosurface_scale、襟翼 kinematic 及舵面单位转换。按源模型实现，不额外添加未定义的舵机滞后。 | FDM-006/009 |
| 同一模型的 aerodynamics | function/property/value、sum/product、1D/2D 查表、地效因子及推进诱导动压依赖，涵盖六轴气动力/力矩和所需辅助量。 | FDM-004/009、NUM-010 |
| 基线运行时 | 六自由度传播、参考包线内重力/大气、空速/地速/气动角、初始条件及更新顺序。 | NUM-001～008、FDM-001/003/007 |
| 地面/外观/输出 | 首批空中任务不实现起降；可将接触模块标为当前任务不可达的受限能力，不能宣称整份模型全部兼容。FlightGear/GUI/CSV 指令不进入热路径。 | FDM-012、SCP-006 |

XML blob 标识：c172p.xml 为 979e5fc1f03253732e3d0656ccc0ad0606acbcf9；eng_io320.xml 为 bbfb976f0a592c8b62baa39785f174c7e70c17f3；prop_75in2f.xml 为 82925a39e8c4804df9922406a5bb9d1f81a69c4c。这里是 Git blob ID，不是文件 SHA-256。

此表是此前案例盘点，不表示所有执行细节已审计。未来明确接入本案例时，必须支持其实际燃油/质量及查表依赖；这不是当前通用阶段的机型实现要求。资产来源及文件内说明须随使用方式记录，当前不复制机型资产。

## 8. 需求与后续验证

| 编号 | 优先级 | 需求 | 用例 |
| --- | --- | --- | --- |
| APP-010 | P1（后续案例） | 若后续选择本案例，采用本地 JSBGym C172 的 Heading/TurnHeading、STANDARD 正奖励与无渲染约定；不约束当前通用阶段。 | TST-214；后续 TST-105/111。 |
| ENV-013 | P1（后续案例） | 本案例使用 3 动作/11 观测与明确原单位边界；不是通用后端的固定维数。 | TST-214；后续 TST-103/111。 |
| ENV-014 | P1（后续案例） | 本案例迁移时明确航迹误差、每步奖励、有效预算和结束语义，任务变体单独命名。 | TST-214；后续 TST-111。 |
| BKE-012 | P1（后续案例） | 后续接入本案例时审计正式基线模型闭包，记录 checkout 差异，不跳过必要功能；暂不要求实现该机型。 | TST-215；后续 TST-102/112。 |

TST-111 计划使用同一组合法动作、初态和目标，分别验证任务纯函数/计数及完整转移；先在相同物理真值上比 MDP，再比较两后端轨迹，避免混淆奖励错误与动力学误差。TST-112 计划核查模型基线、依赖及来源，均交由用户运行。本轮没有编写/运行测试脚本。

尚需设计：坐标/四元数精确约定、积分与子系统时序、数值容差、性能/学习门槛。任务物理频率与控制频率已按参考明确，但不能据此宣称数值实现方案已定。关联 DEC-019/020、CHG-011。
