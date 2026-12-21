# J-space 跨任务实验记录

完整放映页为上一级 tasks.html。文件内嵌数据，离线可直接播放。tasks.mp4 为 128 秒、1440×810、每秒 6 帧的字幕影片。页面下方提供数学、算例、时钟口径和 CSV。

## 如何切换任务

在播放器选择第 1、2 幕的左右任务。它们共享双图编码和 6 个块，各有一个 10 类读出头。第一幕看输入保持不变时重算的两个候选名单。第二幕可选第 0 至 6 个观察点，0 为起点。第 3 至 5 幕切换标准图、困难图和加法。这三项各自从头训练，不能把它们的输入权重互相覆盖。第 6 幕看宽度搜索。第 7 幕切换资源表。第 8 幕看两类干预结果。

脚本也支持单独选择。第一个参数可为 digits、hard、carry 或 pair，第二个为整数种子，第三个为方案字符序列。F 为全宽、S 为直接 64、N 为自然筛选、C 为方向筛选、A 为自动选宽。pair 只训练 F，之后在 tri_tasks_shift.py 内冻结后比较自然、左、右和双头共同方案。

    python -B -X utf8 tri_tasks.py digits 17 FSCNA
    python -B -X utf8 tri_tasks.py hard 17 FSCNA
    python -B -X utf8 tri_tasks.py carry 17 FSCNA
    python -B -X utf8 tri_tasks.py pair 17 F

## 整组复现

请在新副本中运行。已存在的表格、模型和预览用于审计。要完全重跑，在新副本中准备空的 tri_space/tasks、data/mnist 两个目录，按 mnist_manifest.json 核对原项目 data/mnist 中的四个本地压缩文件，复制到新副本 data/mnist。完整检查依赖 56 份本地 checkpoint，reproduce.zip 保留代码、原始记录、报告、动画和图表，不重复打包这 256 MB 的中间权重或原始图像集。运行环境是 Windows、CPython 3.14、NumPy、SciPy、threadpoolctl 和本机 GCC。复现图像导出另需 Chrome、Playwright、Pillow 与 OpenCV。计时均单线程，CPU 没有锁频。原始输出文件用追加方式存储，在数据不完整的情况下不要将两个目录中的结果手工拼接。

    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -shared tri_tasks_native.c -o tri_space/tasks/cpu.dll
    python -B -u -X utf8 tri_tasks.py
    python -B -u -X utf8 tri_tasks_eval.py
    python -B -u -X utf8 tri_tasks_shift.py
    python -B -u -X utf8 tri_tasks_matched.py
    python -B -u -X utf8 tri_tasks_native.py
    python -B -u -X utf8 tri_tasks_adapt.py
    python -B -u -X utf8 tri_tasks_carry.py
    python -B -X utf8 tri_tasks_check.py
    python -B -X utf8 tri_tasks_report.py
    python -B -X utf8 tri_tasks_render.py --save

已有归档可直接重建 HTML 与 MP4。训练的 Adam 和普通单头梯度复用 loc_train.py。其余输出头、平均 Jacobian、稀疏二项分解和候选筛查定义在 tri_tasks.py。tri_tasks_plan.txt 是主实验记录。同宽直接训练、输入分布迁移、困难图续训、八个个位组合、末端权重字典和 C 逐例计时作为追加对照。所有超参数均为本项目实验设定，未宣称最优。

## 如何核算

- fit.csv 为 48 次主训练，steps.csv 与 curve.csv 是同一批 411 个时间点。e1 和 post 分别为首轮末的交接前、刚接手。matched.csv 有 9 条同宽对照，其中一条复用了等宽起步的模型，其余 8 个独立训练。
- time.csv 为 Python 逐例与批处理的 450 次测量。matched_time.csv 为自动和同宽对照的 216 次交错测量。native.csv 为 324 次 C 逐例计时。Python 逐次前向和 C 在一次外部调用内连续逐例处理的开销不同。
- patch.csv 为按块写入，左右目标各 512 例。otherflip 是另一侧的变化率。joint 同时要求目标侧命中新标签与另一侧保持原预测。eligible 要求原图和真实换图在两头都预测正确后再统计。随机项按八次匹配取均值。alt.csv 的 out 直接用末端列，scaled 匹配两种长度。第 6 块和输出层之间没有非线性。
- dual.csv 看不同目标选出的压缩网。domain.csv 与 adapt.csv 是用同一套干净图网络换到困难分布，先不训练，再分别监督训练 2 轮。训练时从干净图模型出发。重置优化器，追加用时未含初训成本。
- counter.csv 检验特定的 4+5 到 4+6。sweep.csv 扫过 d 为 1 到 8，三题为 d 加 9−d、10−d、8−d。各组三题均排除训练集重复。不能把不同组看成完全独立试验。
- calculus.json 记录双精度数值校验。每任务取种子 17 首轮模型和 11 个固定随机输入。七处平均方向都以中心差分 ε=10⁻⁷ 独立验证。梯度对 22 个参数数组分别作单位随机方向差分。二项非负解另用单列与双列最小二乘枚举校验最优残差范数。该检查验证实现，不保证语义正确性。

训练 D 与 A 没有固定相同秒数，比较的是同样 1,410 次更新在相同深度和终宽下的完整代价。不同实验的用时差异应结合多次独立重复解释。手写数字的困难图固定由同一个原图生成，不是新的真实数据来源。整个实验没有验证大语言模型或物理神经网络。
