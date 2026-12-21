# J-space 自动接手实验

打开上一级 auto.html，可离线切换四组、两种自动路径和六个观察块。auto.mp4 是 84 秒默认示例的字幕片。四组以 211、257、307、353 标识。每组同时改变训练种子与留出的高位背景。普通测试题每组一万，八百组三题共享五十个高位背景。未跨研究复用已有模型。独立性只保证本轮同组内的训练、验证、测试背景隔离，以及四个测试折间不重叠。

## 复核留档

在解压后的根目录用 Windows Python、NumPy、SciPy、threadpoolctl 运行，不需要编译器。不要关闭 Python 的断言。软件环境为 CPython 3.14.6、NumPy 2.4.6、SciPy 1.18.0、threadpoolctl 3.6.0。

    python -B -X utf8 tri_flex_check.py
    python -B -X utf8 tri_flex_report.py

check.json 核对 32 个模型的最终准确率和参数形状，复算符号检验尾概率、分配顺序、宽度选择、输入列和偏置继承、各组时钟中位数，并用双精度重算组合损失。它不重演历史时钟。tri_flex_eval.py 在主测量结束后另行重建 16 个交接模型，核对新写回矩阵与保存值。核对中的匹配指同一模型的本机 C 分数与 NumPy 参考的首选类别相同。

## 从头运行

另建一个没有旧输出的新目录，复制解压后根层的所有源码、模板和计划文件。先创建 tri_space/auto 并放入此说明。若要重新打包也放入前篇 tri_space/edge.html。前篇的其他附件和论文沿用原项目链接。需要本机 GCC。每个命令完全退出后再进行下一个，避免不同计时相互干扰。

    New-Item -ItemType Directory -Force tri_space/auto
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -shared tri_flex_cpu.c -o tri_space/auto/flex.dll
    python -B -u -X utf8 tri_flex.py FBH
    python -B -u -X utf8 tri_flex.py JGPD
    python -B -u -X utf8 tri_flex_eval.py
    python -B -u -X utf8 tri_flex_mix.py
    python -B -X utf8 tri_flex_check.py
    python -B -X utf8 tri_flex_report.py
    python -B -X utf8 tri_flex_render.py --save
    python -B -X utf8 tri_flex_pack.py

最后的影片导出需要 Chrome、Playwright、Pillow、OpenCV。报告与动画中的结论文字、断言和组数对应本次留档。新的 CPU 测量会改变搜索路径、模型宽度和最终准确率。若触发器或预算搜索完全不通过，主实验会保留全宽，此时同形混合追测没有交接可比较。请以新产生的 CSV 和各组 JSON 为准。程序会跳过已经有记录的训练，不要将两次运行的测量文件混放。

## 数据与时间

- tri_flex_plan.txt 是开始本轮主实验前保留在本地的规则，未外部注册。M 为看过主实验结果后的追加观察。所有选择只读取训练及验证集。M 使用先前设计，因此沿用测试划分的比较仅供探索。
- scores.csv 是 28 次主训练。F 与 B 都用全宽，B 与其余非 F 路径用相同复习。H 第一轮末直接定为 40，J 让时间与分数决定实际结构，G 仅用真实题对独立选宽。P 和 D 复制 J 结构，P 用题对名单，D 从头训练。两者为条件对照，未再次计入 J 发现结构的费用。curve.csv 的 e1 到 e6 对应轮末，post 为紧接着该轮的交接。post.csv 是真实改题与内部干预的保真度。speed.csv 的 round 为 0 或 1，表示首次与反序复测，每组中位数再求均值。mixscore.csv 和 mixspeed.csv 为追加的独立计时批次。
- run_组别_方案.json 保留训练时钟、选择费、各轮参数形状和接手细节。J、G 的 events 为触发检查。details 下的 grid 为每个实测候选，ids 为每块按原编号排序的保留名单，rank 为按打分排序的原编号，均从 0 开始。动画编号从 1 开始。M 的 tries 含验证过的全部组合，best 从第一块写到第六块。每块可采用 J 或 T。NPZ 保存 e1 至 e6 和适用的 post 权重，每份存档按输入矩阵与偏置、六组 U b W、输出矩阵与偏置排列，共 22 个数组。
- 耗时由本机单线程 CPU 实测，未锁频。训练包括初始化、更新、抽题和判据实际运行，扣除诊断存档复制。不含公共数据生成、写盘和离线评估。部署存储只计 FP32 参数。推理从已编码的 60 维输入算到十个原始分数。第一轮和反序复测的绝对时钟明显不同，切勿把不同轮次的分子、分母拼接。

