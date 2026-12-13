# 通用三维查表与函数导入

状态：**CHG-021 已编写三维表、XML 导入及 22 项测试，待用户运行。** 历史 94 项通过对应 CHG-020；本轮修改共享表导出与函数解析后，完整回归预计 116 项，尚未执行。关联 NUM-010、BKE-006/014/019、DEC-024、TST-222/318/319。

## 1. 需求及复用

| 编号 | 层级 / 优先级 | 契约与验收 |
| --- | --- | --- |
| BKE-019 | L0/L1，P0 | 三维表保留各二维切片独立网格；按相邻切片分别做行列插值/夹紧，再沿第三轴插值/夹紧。支持批量查询、float32/float64、明确所有权和非有限诊断；严格导入对应 XML 子集，保留来源报告。TST-318/319。 |

扩展 NUM-010 的通用插值及 FDM-008/009 模型子集，遵守 SCP-008～011/017/020、SIM-001～004/007/008。用途包括多变量气动/推进系数或其他标定图，不固定参数名称、物理单位、机型或动作维数。

复用现有 Table2D 验证、轴检查、区间定位及 Torch searchsorted/lerp/广播/索引，XML 继续使用标准库 ElementTree。新增的必要部分是不同切片网格的批量选择、第三轴插值和导入契约；没有另写通用插值库，不增加依赖。一般 CPU 插值器不能直接替代设备驻留、多环境可广播的 Torch 热路径。

## 2. 数学接口与生命周期

从 `jsbsim_torch.math` 导入 `Table3D`：

```python
Table3D(table_breakpoints, slices)
table(row_query, column_query, table_query)
```

- 外轴 `table_breakpoints` 为非空、有限、严格递增浮点向量 `[K]`。slices 为恰好 K 个 Table2D，各自行/列轴均非空、有限、严格递增，表值有限。所有张量使用相同 device/dtype（float32 或 float64）。
- 每个切片可有不同断点、不同网格尺寸及不同工作范围。先在两个相邻切片各自计算二维值，再线性插值第三轴；不能先将不同网格重采样为同一个网格。共享网格时等价于三线性插值。
- 查询为相同 device/dtype 的 Tensor，支持标量及多维广播；一般仿真传 `[N]`。越界在每个切片的对应轴端点夹紧，第三轴越界选择端点切片，不外推。
- 任意轴查询为 NaN/Inf 时，输出 NaN，单节点轴也不例外；结构错误直接抛异常。没有静默搬运设备、变更精度或用零补缺失属性。
- 数学接口允许单个外轴断点及单节点行/列轴，表示该方向常量。梯度仅声明有效网格单元内部、关于查询值的分段梯度；不承诺断点/非有限值处可微。
- 构造时复制并重新验证输入表，源切片/外轴之后修改不影响已构造三维表。表属于固定模型配置，构造后的对象按只读契约使用；参数与表值不建立训练梯度。它没有动态历史，也不需要在 reset 时重置。
- 运行时快照不保存函数/静态表。调用者的 model_id 仍需绑定源数据与模型代码，恢复前重建匹配配置；XML SHA-256 可用于数据身份。

示意（未单独执行）：

```python
import torch
from jsbsim_torch.math import Table2D, Table3D

rows = torch.tensor([0.0, 1.0])
columns = torch.tensor([0.0, 1.0])
lower = Table2D(rows, columns, torch.tensor([[0.0, 1.0], [1.0, 2.0]]))
upper = Table2D(
    torch.tensor([0.0, 0.5, 1.0]),
    torch.tensor([0.0, 2.0]),
    torch.tensor([[10.0, 14.0], [10.5, 14.5], [11.0, 15.0]]),
)
table = Table3D(torch.tensor([0.0, 1.0]), [lower, upper])
result = table(torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([0.5]))
# 预期 6.25：下片 1.0、上片 11.5，再取外轴中点。
```

## 3. XML 子集与报告

函数入口仍为 `<functions>`，不是整机 XML。三维 `<table>` 必须恰有三个 independentVar，lookup 分别为 row、column、table，可任意声明顺序；属性引用继续支持负号、依赖排序及明确缺失报错。各轴/表值保留源单位，边界由调用者转换。

```xml
<functions>
  <function name="map">
    <table>
      <independentVar lookup="row">x</independentVar>
      <independentVar lookup="column">y</independentVar>
      <independentVar lookup="table">z</independentVar>
      <tableData breakPoint="0">
          0 1
        0 0 1
        1 1 2
      </tableData>
      <tableData breakPoint="1">
          0 1
        0 10 11
        1 11 12
      </tableData>
    </table>
  </function>
</functions>
```

每个 tableData 使用精确拼写 `breakPoint` 和二维数值格式（首行列断点，其余行为行断点加表值）。外轴断点按 XML 出现顺序严格递增，不自动排序。为与所参考原生 XML 维数判定一致，三维 XML 至少两个切片；直接数学 API 的单切片扩展不能用它宣称原生单切片三维 XML 支持。

拒绝重复/缺失 lookup、缺失/非有限/乱序/重复外轴断点、空/非法数值、未知属性/元素、嵌套 tableData、四维及以上表。当前仅接受 row/column/table，不接受 axis1/axis2/axis3 别名；`name/type` 等其他 table 属性沿用既有严格拒绝约定。无法解析的切片按索引提示，不把无效输入补零。旧一维/二维数据格式及限制保留。

FunctionGraph.report() 保持原始来源、摘要类型、SHA-256 与许可证标签，新增 `supported_table_dimensions=[1,2,3]` 及 `table_3d_grid` 边界说明。这是支持范围元数据，不表示每个图都使用三维表，也不表示原生数值验收已完成。

## 4. 批量实现与参考来源

构建期将变网格切片打包为 `[K,Rmax,Cmax]`，保留每片真实尺寸，坐标轴用 +Inf 填充、表值填充不参与有效索引。热路径只按每条查询选出的相邻切片批量索引，并按真实尺寸夹紧，不遍历环境或全部切片。共享网格使用已有公共轴区间搜索，避免为每条查询复制网格。只在构建期有固定切片循环、参数校验及 CPU 同步；运行期没有 XML 解析或显式 CPU/NumPy 往返。

代价：配置存储随 `K*Rmax*Cmax` 增长；变网格路径临时选轴随查询数和最大行列数增长。极不均匀网格有填充开销，目前没有稀疏压缩或性能通过证据。device/dtype 在构建期确定，不在线修改固定表参数。

静态读取 `thirdparty/jsbsim` 的 v1.3.3 / `66f7fafc07fe13e7ede9db20873030fed2881713`：

- `src/math/FGTable.cpp`：独立 lookup、切片 breakPoint、维数及递增检查，GetValue(const double*) 的端点夹紧与逐切片插值。
- `src/math/FGTable.h`：三维 row/column/table 声明及各片不同网格示例。头文件旧伪代码的 lowercase breakpoint 不作为接受别名的依据，采用实现和完整示例中的 breakPoint。

未切换或修改第三方 checkout。上游还支持更高维等其他功能，本轮不扩大兼容声明。第 14 号原生离线参考工具仍只包含其原定模块/维数，本轮没有新增真实原生三维数据；源码阅读和解析算例不能代替 TST-313。

## 5. 验收与用户命令

| 用例 | 范围 | 状态 |
| --- | --- | --- |
| TST-222 | 人工审阅 BKE-019、插值/夹紧语义、不同网格、单位/所有权、XML 限制、出处及复用。 | 待用户审阅。 |
| TST-318 | `test_tables_3d.py`，12 项：非均匀网格三线性多项式、广播/标量、独立切片网格及边界、单节点、非有限、内部/夹紧梯度、两种精度、参数所有权、非法输入及单/批一致。 | 已编写，待用户运行。 |
| TST-319 | `test_expressions_3d.py`，10 项：lookup 顺序、负号/前向依赖、不同网格、两种精度/梯度、缺失/非有限/非法属性与数据拒绝、出处报告及批量仿真/重置/快照。 | 已编写，待用户运行。 |

先独立运行新模块：

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_tables_3d.py -v
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p test_expressions_3d.py -v
```

共享数学导出和旧表解析有修改，建议再运行完整回归，静态统计预计 116 项：

```sh
uv run --locked --package jsbsim-torch -m unittest discover -s packages/jsbsim_torch/tests -p 'test_*.py' -v
```

资源估计：小网格、小批次，新增积分场景约百个物理步；CPU 每模块数秒至几十秒、全套数分钟内、进程内存约 1 GB 以内，均未测量。无新增依赖、飞机文件或原生构建要求。默认 CPU；CUDA 必须由用户显式选择，设备规则见 [测试 README](../packages/jsbsim_torch/tests/README.md)。

通过标准：退出码 0 且全部 OK。默认 float64 使用 1e-10 绝对/相对容差；三维非均匀网格 float32 使用绝对 2e-5 / 相对 2e-6，其他独立已知值按脚本定义。默认输出终端，可保存到 `outputs/backend-tests/<模块>-cpu.log`。助手没有运行导入、类型检查、测试、仿真或基准；不将历史 94 项通过移用于本轮修改。
