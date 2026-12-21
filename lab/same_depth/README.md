# 同深度训练复核

打开 same_depth/index.html。页面内嵌全部动画数据。上方“查数据”可看表格。原始 CSV 分组为 primary（主试验）、back（先缩宽，再全宽，再加选择）、back_reverse（先选择，再缩宽）、controls 和 no_lens（固定终宽对照）、audit（交接瞬间）、reps（Digits 结构探索）、trace_curve（固定种子另行重放）。pilot 是历史预试，保留为探索记录。交叉熵用自然对数，acc 是比例，ms 是毫秒。训练计时从内存已有样本开始到最后一次更新，含模型和优化器初始化，未包含输入文件解压、独立测试、导出和审计。

## 安装和数据

参考 same_depth/environment.txt 中的 Python、NumPy、SciPy、scikit-learn、threadpoolctl 环境。CPU BLAS 使用一个线程。将原始 MNIST gzip 文件放在脚本同级的 data/mnist 下，文件名和 SHA256 见 same_depth/mnist.sha256。数据本身未打包。Digits 由 scikit-learn 提供。机器、系统负载与 BLAS 差异会影响计时和浮点结果。

## 复核归档中的权重

在副本目录中运行 python -B sd_verify.py。它检查参数量、准确率、中心差分、交接读数和示例连线。它也会重建种子 17 的第 2 轮校准记录，更新环境与交换明细。sd_verify.py 中浮点一致性断言基于本次环境，其他环境可能需要单独分析差异。track.json 中通道、单元、图像按 1 开始，swap.json 中数字标签按 0 开始。审计时发现原 U 列必须显式复制以免被后续训练覆盖，归档数据已用第 2 轮权重重建并复算分摊总和。

## 全部重跑

请在全新副本中运行。将归档的 same_depth 改名留作对照，建一个空的 same_depth 目录。主表脚本会追加记录。各命令顺序运行，避免计时互相干扰。

    python -B depth_prune.py mnist independent 17,29,43,61,83 full,J primary
    python -B depth_prune.py digits independent,shared,plain 17,29,43,61,83 full,J reps
    python -B depth_prune.py mnist independent 17,29,43,61,83 norm,random controls primary
    python -B depth_selective.py
    python -B depth_audit.py
    python -B depth_no_lens.py
    python -B sd_verify.py
    python -B sd_reverse.py
    python -B sd_build.py

sd_build.py 中少量说明文字及 sd_movie.js 的逐个通道讲解对应本次归档实验。新环境下展示前需对照新结果修改相关叙述，尤其是时间、通过次数、反传快慢及校准宽度。展示输出还需复制 protocol.txt、mnist.sha256 到新输出目录。渲染 MP4 需 Playwright、Chrome、Pillow 和 opencv-python，运行 python -B sd_export.py --save。动画不包含音频。

## 如何解读

只将同深度、同随机种子、同数据顺序、同更新预算各自配对。已知终宽的对照可检验排序和重构选择，无法说明无需校准就能找到合适的宽度。第二轮的响应误差是对测试集图像在投影后注入同一次干预的结果。测试集未用于选宽。该实验没有测量达到相同目标精度所需的最短训练时间。结论适用于固定预算及本次任务。未测峰值、能耗或 GPU。
