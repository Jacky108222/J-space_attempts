# 连续进位中的 J-lens 与缩宽实验

从上一级 edge.html 打开放映页。edge.mp4 是同样八幕的 128 秒字幕片，画面 1440 × 810，每秒 6 帧。网页可在第二幕替换题目、写入位置、网络，第四幕切换选宽用的种子，第五、六幕换训练路径，第七幕比较状态差与写入长度，第八幕检查精度与 20% 时间预算。动画样例为种子 109，汇总曲线是三个种子的均值，选宽种子控件仅影响第四幕。网页嵌入了动画所需数据。校验文件与 ZIP 在发布目录并列，ZIP 内不重复嵌套自身。前篇 tasks.html 仅附作实验背景，其配套资源和用户原论文沿用原项目路径。

## 从输入到评分

任务程序在本机生成两组三位十进制数，用六个十维独热向量表示，目标是和的百位，取值 0 到 9。测试时区分普通分数和连续进位。三题每次只将第二加数增加一，前一步不应改变百位，后一步必须改变。模型要把同一组三题全答对。每个拆分只使用各自的无序高位组合。数据划分只有一次，训练、验证、测试各含 4040、505、505 个背景，进位三题各用其中 400、50、50 个。全体 800 组三题共享 50 个测试背景。普通题和三题之间在同一拆分内允许相交，不能将两个测试指标当成独立样本。

tri_edge_plan.txt 是本地先写的实验计划，没有在外部注册。首轮的 F、S、C、T、J、A 以及复习版本 B、R、G、H 用于主比较。W 是首轮验证否决后加入的延后选宽，Y 为随后从头训练的同宽参照。错位标签、位移长度以及 32、48、40 的预算比较属于追加分析。看到 32 和 48 的结果后才加入 40。这些比较沿用原来的测试背景，不能独立验证宽度的最优性或跨任务推广。脚本不读取外部图像集。

固定 6 个残差块，起点和各块输出保持 64 维，宽度 k 只改变块内部 ReLU 单元。FP32 参数量等于 4554 + 774k。缩宽时按层保留选中的输入列和偏置，求解新的写回行，随后所有保留权重继续训练。逐题推理无需存储 J-lens 或对照题。干预诊断则需对照状态，不能抵扣推理时钟。训练中样本替换不增加优化步数，每个种子 1410 步、36 万次训练输入，另有校准和验证前向，其耗时包含在接手组训练成本内。普通题和三题均以原始分数的最大项判定。

## 直接核对结果

在解压后的根目录运行。归档含 63 个 NPZ，21 张 CSV，程序、动画和示例。仅核查结果不需要 C 编译器或浏览器。请使用启用断言的 Python。核对程序按文件检查记录数和关键约束，从每份终点权重复算单题与三题准确率，检查同源候选的继承、组间隔离和 J 的部分打分。它不会重演过去的时钟读数，也没有对所有 CSV 的所有浮点列逐一重算。

    python -B -X utf8 tri_edge_check.py

## 从头训练

在另一个新目录只放归档根层的源码、模板、实验计划，将本 README 复制到该目录的 tri_space/edge。若要打包也放入前篇 tri_space/tasks.html。不要混用新旧表，训练和计时程序按已存在的行跳过进度。测试环境为 Windows 11，CPython 3.14.6、NumPy 2.4.6、SciPy 1.18.0、threadpoolctl 3.6.0、GCC。训练时限制 BLAS 到一个线程。复现导出另需 Chrome、Playwright 1.61.0、Pillow 12.3.0、OpenCV 5.0.0.93。本机未锁频。其他环境的浮点舍入、宽度选择、计时可能变化，断言针对留档结果。报告中的解读文字与动画旁白对应这次实验，重跑若数值变化需要与 CSV 复核。

    New-Item -ItemType Directory -Force tri_space/tasks
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -shared tri_tasks_native.c -o tri_space/tasks/cpu.dll
    python -B -X utf8 -u tri_edge.py
    python -B -X utf8 -u tri_edge_wait.py
    python -B -X utf8 -u tri_edge_eval.py
    python -B -X utf8 -u tri_edge_control.py
    python -B -X utf8 -u tri_edge_delta.py
    python -B -X utf8 -u tri_edge_budget.py
    python -B -X utf8 -u tri_edge_budget.py --middle
    python -B -X utf8 -u tri_edge_repeat.py
    python -B -X utf8 tri_edge_check.py
    python -B -X utf8 tri_edge_report.py
    python -B -X utf8 tri_edge_render.py --save
    python -B -X utf8 tri_edge_pack.py

## 查原始记录

- fit、times、curve、units 保存主训练和 W 的总耗时、各轮时钟、学习曲线和第一加数个位分组。e1 至 e6 是各轮最后一次更新之后的状态，post 为同一轮紧随其后的接手状态。direct 与 samek 保存 Y 的终点与 W 对比计时。
- gate、plain2、late 分别在第 1 轮、普通第 2 轮、复习后第 2 轮记录验证试宽的全过程。audit 和 ablation 对应接手瞬间与独有单元消融。patch、delta、delta_extra 对应写入和位移追测。joint 的分母为全体三题组，conditional 只看原网能答对的组。
- budget、budget_times、budget_curve 只含三种追加宽度。budget_speed 是先测 32、48、64、192 的原始记录，middle_speed 才是再加 40 的统一复测。后者采用同一 C 稠密内核，每个网络每种子 7 遍，每遍顺序处理 1 万题，取每个种子的中位数再对三个种子做算术平均。比较均值的比值，再分别核查每个种子。
- timing 为原始 11 组的 5 遍测量，zero=1 仅跳过 ReLU 为零的写回行，仍需计算激活。repeat 记录锁定 40 宽、参照 F 和 B 后的三轮七遍追加测量，独立列出，沿用原有权重。时间从就绪的 60 维输入量至 10 个分数，不含编码、文件读写、跨进程启动和网络传输。不要跨计时轮次拼接分子与分母。
- sec 为完整训练秒数扣除诊断快照复制，含初始化、实际方向估计、校准、试宽、回归、抽题和更新，公共数据准备、离线诊断和文件存取单列在外。handoff 是其中的接手用时。存储是部署时纯参数字节，不含 Adam、激活、临时矩阵、中间存档和程序开销。
