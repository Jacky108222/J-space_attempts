# 09　六块字符网络的方向与删权

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/tri_space/six.html)

## 研究问题

方向选权是否优于自然激活和相同终宽的普通网络？

## 怎么做

五个种子各有九个方案。先读三种冗余讲义，再看稀疏分解、双方向交换与六块神经元名单。在同一个父网络中分别移除独有单元。

## 实测与解释

完整 F、自然筛选 N、有符号交换 J 的下一字符准确率分别约 55.42%、54.60%、54.53%，平均训练约 15.79、8.47、9.86 秒。缩小有收益，J 对 N 未显示稳定优势。

## 结论边界

比较方向时必须说明是从共同父状态开始还是从每个网络自己的状态开始。直接小网 S 也有参考价值。不能将 Jacobian 切块的局部节省当作端到端加速。

## 如何复核

从 six.csv 的训练秒数与准确率开始，按种子、步数对齐 six_curve.csv。再看六个块中 J、N 与负对照独有集合的干预误差。历史任务的完整脚本在复现包中。

- [总演示](../../lab/tri_space/index.html)
- [方向形成](../../lab/tri_space/origin.html)
- [稀疏空间](../../lab/tri_space/jspace.html)
- [区域选择](../../lab/tri_space/regions.html)
- [数学讲义](../../lab/tri_space/math.html)
- [九方案主表](../../lab/tri_space/six.csv)
- [删除对照](../../lab/tri_space/six_negative.csv)
- [复现包](../../lab/tri_space/replay.zip)
