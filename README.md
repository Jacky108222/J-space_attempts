# J-space for PNNs

**[进入离线实验目录](index.html)　·　[最新交互报告](lab/tri_space/pulse.html)　·　[两折追加验证](lab/tri_space/pulse.html#follow)　·　[数学推导和重训](lab/tri_space/pulse/README.md)**

研究问题是如何识别对自然计算真正重要的隐藏单元，减少训练和推理资源，同时尽量不丢失困难样本上的能力。当前主实验为三位数加法百位预测。历史章节还包含手写图像、浅层与递推网络、连续字符预测。

## 下载与离线查看

安装 Git 和 Git LFS 后运行以下命令。进入下载目录，双击 **index.html** 查看交互报告。GitHub 网页中打开 HTML 文件会显示源代码。

~~~sh
git lfs install
git clone https://github.com/Jacky108222/J-space_attempts.git
cd J-space_attempts
git lfs pull
python -B check_release.py
~~~

两份较大的复现包由 Git LFS 保存，分别为 lab/tri_space/edge/reproduce.zip 和 lab/tri_space/recheck/review.zip。如果这两份文件只有几百字节，请在仓库目录内执行 git lfs pull。部分历史页面使用本机 PDF 页码链接，可直接查看 [J-space 论文在线版](https://www.transformer-circuits.pub/2026/workspace/)。

## 先看这三个现象

1. **同样多的训练样本位置，复习哪些题很重要。** 在主体四折，普通全宽的连续三题全对率为 61.35%，分组复习后为 82.57%。另外两个测试折中，全宽分组复习也超过普通全宽。分组依据来自训练标签，不能算作方向选权的贡献。
2. **缩宽节约了资源，但困难题没有保住。** J 引导加分组复习的 H 训练约 6.40 秒，含筛选约 0.47 秒和复习准备约 0.31 秒。完整 F 约 17.11 秒。H 使用 118.6 KiB 部署参数，单题约 4.02 μs，占 F 的 16.12%。普通题 98.47%，三题全对只剩 36.21%。四折中没有一折同时满足单题最多降 1 个百分点、三题最多降 2 个百分点和耗时不超过全宽 20%。
3. **能改答案的位置与适合删权的位置要分开检验。** 追加两折都复现了第三块和第五块的方向作用顺序反转，但按前三块局部差、后三块方向引导的顺序筛选，两次都不及反向顺序。H 与纯局部差 U 的相对名次也随测试折变化。

[看神经元动图](lab/tri_space/pulse/units.gif)　·　[看方向移植](lab/tri_space/pulse/geometry.gif)　·　[看训练热图](lab/tri_space/pulse/evolution.png)　·　[看追加结果](lab/tri_space/pulse/follow.png)

## 研究路线

初看建议按 01、02、03、13、15、16 阅读。要核对是否加速，可从 07、12、14、15 的完整时钟和同宽基线入手。按研究问题合并了相关试验，各专题 README 均说明方法、结果、限制和复核入口。

|专题与说明|演示或数据|要检验的问题|
|---|---|---|
|[01　从像素到 J-lens 接手](experiments/01_birth/README.md)|[打开](experiments/01_birth/J_lens_complete.html)|原本的隐藏层、系数交换和权重接手，分别改动了什么？|
|[02　18 维状态与 24 条修正通道](experiments/02_recurrence/README.md)|[打开](experiments/02_recurrence/J_lens_recurrence.html)|每一轮递推读入了什么，为什么 24 个中间值又能更新一个 18 维状态？|
|[03　系数交换、可逆性与因果审核](experiments/03_swap/README.md)|[打开](experiments/03_swap/J_space_commute.html)|同一个系数排列做两次能否复原，与改变分类或保持网络函数有什么区别？|
|[04　宽度扫描与学习曲线](experiments/04_scale/README.md)|[打开](experiments/04_scale/J_lens_atlas.html)|隐藏层变宽时，方向选择的开销能否靠少算几个模块抵消？|
|[05　双向量递推与真实跳过](experiments/05_vector/README.md)|[打开](lab/mnist_jlens_sample_routing/VECTOR.md)|逐张 SGD 中，能否用两条向量表示递推矩阵？训练与推理跳层是否胜过同秩普通网络？|
|[06　浅层网络早接手与固定小网](experiments/06_shallow/README.md)|[打开](lab/short_lens/index.html)|如果只有一个隐藏层或线性瓶颈，早接手是否比直接训练小网划算？|
|[07　深层早退与同深度 MNIST 训练](experiments/07_depth/README.md)|[打开](lab/same_depth/index.html)|同样六块深度、同样更新次数下，接手后的完整训练成本如何变化？|
|[08　字符预测的局部冗余](experiments/08_local/README.md)|[打开](lab/local_space/index.html)|连续输入时，当前字符是否只需要某些权重组？能否在实际推理前选出来？|
|[09　六块字符网络的方向与删权](experiments/09_space/README.md)|[打开](lab/tri_space/six.html)|方向选权是否优于自然激活和相同终宽的普通网络？|
|[10　MNIST、扰动图、双图切换与加法](experiments/10_tasks/README.md)|[打开](lab/tri_space/tasks.html)|同一张输入图保持不动，仅改变读出任务，活跃的方向和单元是否变化？|
|[11　真实邻题与进位边界](experiments/11_carry/README.md)|[打开](lab/tri_space/edge.html)|普通题做对后，当只改变一个个位时，百位能否先不变、再进一？|
|[12　自动接手与实测选宽](experiments/12_auto/README.md)|[打开](lab/tri_space/auto.html)|不预先指定 48 个单元，能否决定在哪一轮接手、每块留下多少？|
|[13　单输入交换选权](experiments/13_self/README.md)|[打开](lab/tri_space/self.html)|不预先提供进位题对，能否从普通输入自己的 J 空间中得到删除名单？|
|[14　独立双精度复算与同种子重训](experiments/14_audit/README.md)|[打开](lab/tri_space/recheck.html)|同一权重是否能复算出相同分数，重新训练时能否得到同样的层宽、速度和答案？|
|[15　局部响应、分组复习与 J 引导](experiments/15_pulse/README.md)|[打开](lab/tri_space/pulse.html)|很少改变标签的输入位置是否值得复习？把局部激活变化投向 J 方向是否有额外收益？|
|[16　几何作用随深度变化的后续验证](experiments/16_follow/README.md)|[打开](lab/tri_space/pulse.html#follow)|末轮几何干预的分层差异，能否决定首轮接手应该在哪几块用 J 引导？|

## 文件与复算

- 本目录是后续工作根目录。当前实验的 Python 和 C 源码在 [lab](lab/README.md)。在 lab 中运行命令。主体四折和追加两折使用同一套脚本，历史数字、方法限制和完整重训顺序见 [主实验说明](lab/tri_space/pulse/README.md)。
- [最近的结果目录](lab/tri_space/pulse)直接存放 68 份模型和相应训练记录。主表与 follow_ 开头的追加表分开统计。七个检查点见 evolution.csv。每次推理的 10 个分数在稠密和跳零内核间逐值核对，标准时钟与完整训练时间分开报告。
- 历史章节优先从主题 README 打开。早期实验的源码、权重或记录按各自发布格式封存在对应 ZIP 中。重跑时解压到单独目录，不要将不同版本脚本混写。第 13、14 章共用 review.zip，内部的 reproduce.zip 是原版。原版包内的路径说明指解压后的工作目录。
- 研究笔记包括 [J-lens 通用推导](theory/J_LENS_GENERAL.md)、[波形模型中的稀疏重构](theory/JSPACE_THEORY.md)、[历史讲义](theory/J_space_lecture.pdf) 和 [三种冗余](lab/output/pdf/J_space_three.pdf)。早期讲义对应各自模型，最新主张以 15、16 的原表为准。
- [核对清单](SHA256SUMS.txt)记录发布时的文件摘要。可在本目录运行 `python -B check_release.py`。修改代码或重生结果会改变摘要。请在新结果目录中继续研究，不覆盖旧基线。

### 快速验证

从本目录进入 lab 后执行。独立双精度代码只需要 Python、NumPy 和 threadpoolctl。无需训练，也不用编译 DLL。

    Set-Location -LiteralPath .\lab
    python -B -X utf8 tri_pulse_check.py
    python -B -X utf8 tri_pulse_check.py --follow

Windows 参考环境为 CPython 3.14.6、NumPy 2.4.6、SciPy 1.18 和 threadpoolctl 3.6。重训需要本机 GCC。渲染另需 Pillow、Playwright 与 Chrome。早期项目工具按各自 README 准备。

## 方法边界与来源

[J-space 原论文](https://www.transformer-circuits.pub/2026/workspace/)提供平均 Jacobian 方向和坐标干预的概念。[物理耦合学习](https://arxiv.org/abs/2011.03861)启发了对局部状态变化的比较，另见 [PNN 综述](https://pubmed.ncbi.nlm.nih.gov/40903603/)。这里的剪枝、路由、复习与两向量递推是不同的数字实验。所有性能数字来自本机 CPU，没测物理器件能耗。跨折训练背景有重叠，训练种子与折绑定，不能把层数、重复测速或相邻算式当作独立训练次数。

## 保留范围

保留可核对的基线、有效对照、能排除错误解释的负结果、数学说明和代表性动画。移除临时缓存、重复稿、废弃试跑、散落的中间渲染和没有独立结论的重复包。
