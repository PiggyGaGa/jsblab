# math

单位、坐标和批量数学工具的薄连接层，优先复用成熟实现。不得放任务逻辑或重写通用数学库。

关联 NUM-001～010、SCP-008、ARC-011；人工审阅 TST-209，未来 TST-101。

units.py、rotation.py、tables.py 支持 SI、wxyz/FRD/NED 和 1D/2D 夹紧插值；用户已运行 TST-301～303 共 12 项并通过（CHG-016），范围见第 13 号需求文档。

CHG-021 添加 Table3D：按相邻二维切片各自网格插值/夹紧，再沿外轴插值；构建期打包，热路径批量索引，共享网格复用已有搜索。支持单节点、广播、查询梯度，保留非有限诊断。NUM-010、BKE-019、TST-222/318（12 项）及共享修改后回归待用户执行，契约见 requirements/16-three-dimensional-tables.md。
