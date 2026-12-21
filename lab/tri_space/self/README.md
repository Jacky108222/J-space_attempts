# 从单个输入发现冗余权重

打开上级 self.html。七幕动画共 98 秒，可切换四个训练组、六个残差块和两种名单。self.mp4 为相同的默认演示，1440 × 810，6 帧每秒。四个输入都取各组用于移除测试的第一个训练样本。动画按 1 开始显示神经元位置，数组从 0 开始，类别数字本身始终从 0 开始。

## 实验边界

tri_self_plan.txt 是训练前写下的本地计划。首版在训练时发现大量零位移，随后在没有查看测试分数的情况下增加 tri_self_active_plan.txt 中的修订规则。首版记录在 tri_space/self，修订版在 tri_space/active。两版共用 4 次全宽训练，合计 44 次完整训练。两版分别有 24 份结果，因为每版都独立重测全宽推理。相同权重的重复测量不应算成新训练。

所有路径的训练样本都是普通单道加法。一次输入只编码六个数位。训练更新仍使用百位标签。选权阶段不读取正确标签，不构造题对。普通验证输入按两个加数分别去掉个位后所得的无序数对汇总统计，仍然用到了任务的分组结构。没有指定特殊题复习，也没有从训练集中排除自然出现的进位题。连续进位三题仅在所有训练完成后的 tri_self_eval.py 和离线复核程序里构造。未在其他任务上重复本轮实验。

F 为全宽 192。J 为内部交换和逐个移除。N 只取自然激活能量。R 使用匹配随机扰动。L 用平均 Jacobian 做一阶近似。D 从头直训。N、R、L、D 使用 J 选出的同形网络，D 从第一步采用该形状，其他三种在同一时点接手。它们用来区分选权贡献，不重复计入 J 的前置搜索。若 J 回退全宽，仍保留该组的全部时钟。随机对照并未刻意匹配每个方向的激活分布或隐藏状态是否属于真实数据分布。

## 直接复核历史数据

解压后在根目录执行。仅复核权重不需要 C 编译器、浏览器或外部数据集。Windows 11、CPython 3.14.6、NumPy 2.4.6、SciPy 1.18.0、threadpoolctl 3.6.0。保留 Python 断言。

    python -B -X utf8 tri_self_trace.py
    python -B -X utf8 tri_self_trace.py --active
    python -B -X utf8 tri_self_report.py

两个 check.json 各自核对 24 个终点、336 次计时、组间隔离、符号判据及已测时间筛选。trace.json 重新计算平均导数、示例位移、选中的输入列和偏置、自然激活岭回归残差及展示单元的交互效应。核查时把 ReLU 输出显式置零，再乘写回矩阵，与训练筛选时从状态减去该行贡献的实现比较。复核不会还原过去的时间波动。

## 完整重跑

在空的新目录中只复制根层的源码、模板、两份计划和本说明。不要混入已有模型或表格。原始脚本按已有的 JSON 断点跳过。重跑应让各计时任务串行执行。需要 Windows GCC，动画另需 Chrome、Playwright、OpenCV 和 Pillow。

    New-Item -ItemType Directory -Force tri_space/auto
    New-Item -ItemType Directory -Force tri_space/self
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -shared tri_flex_cpu.c -o tri_space/auto/flex.dll
    python -B -X utf8 -u tri_self.py F
    python -B -X utf8 -u tri_self.py JNRLD
    python -B -X utf8 -u tri_self.py JNRLD --active
    python -B -X utf8 -u tri_self_eval.py --active
    python -B -X utf8 -u tri_self_eval.py
    python -B -X utf8 tri_self_trace.py
    python -B -X utf8 tri_self_trace.py --active
    python -B -X utf8 tri_self_report.py
    python -B -X utf8 tri_self_render.py --save
    python -B -X utf8 tri_self_pack.py

打包前把本说明放回 tri_space/self/README.md，并复制前篇 tri_space/auto.html 供查阅。前篇自身的附件沿用原项目。原始运行使用本机已有的同一 C 内核。训练单线程、未锁频。因选择条件包含实际耗时，重新运行可能改变层宽、准确率和计算路线。报告中的文字、默认演示和复核断言对应留档运行。若没有任何模型接手，就没有删权比较表，此时请直接查看模型和原始 CSV。

## 文件索引

每个实验目录中的 scores.csv 为终点，curve.csv 为各轮及接手后 post 的存档，time.csv 为交错计时，swap.csv 为独立普通样本的方向测试。drop.csv 是与其他路径各自独有单元的等量删除实验，swap 和 carry 都是相对响应误差，越大说明移除这些单元影响越大。按层记录不等于独立训练。每组的共同测试数据量见 scores.csv 的 total 列。模型文件按 model_组别_路径 命名。NPZ 内 e1 到 e6 代表各轮末的状态，post 代表接手瞬间。每组数组依次保存输入权重、偏置、六个块的 U b W、读出权重和偏置。

模型 JSON 的 events 记录触发过程。choice.grid 包含所有实测候选与每次校准时钟，choice.ids 是每块保留的原始位置，choice.stats 是真实归一化分量与首样本响应。位移是修订版的相同输入内部交换，与原题的正确标签无关。active/trace.json 中的 example.z 是交换前后十个原始分数，example.gap 是目标减来源，example.ref 是两个分差相减。layers 中 units 的 no 是删除后的交换响应，change 是两次交换响应相减。

单次耗时指就绪输入到十个分数的 C 内核平均每题时间。每个路径、每组、每方向计时 7 遍，每遍按序计算 1 万条，先取中位数再对四组平均。时间比例为对应均值之比。训练时钟扣除记录权重存档的复制成本，包含真实执行的方向估计、选权和搜索。训练数据准备、离线重跑、落盘不计。存储仅统计 FP32 参数字节。权重和源码归档不含二进制 DLL。
