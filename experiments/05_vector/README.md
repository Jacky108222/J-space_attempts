# 05　双向量递推与真实跳过

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/mnist_jlens_sample_routing/VECTOR.md)

## 研究问题

逐张 SGD 中，能否用两条向量表示递推矩阵？训练与推理跳层是否胜过同秩普通网络？

## 怎么做

对角激活导数左乘共享权重时，递推矩阵可写成行缩放后的共享权重加对角项。对每个输入更新两条临时向量，训练参数在样本之间继承。保留有限扰动、切断实验和独立的同秩计时。

## 实测与解释

历史真实跳过复测中，自适应 10% 方案的训练时钟为同秩单层的 106.626%，始终递推为 149.100%。降低递推次数有用，但同秩基线仍更快。

## 结论边界

分段线性区域和决策路径固定是局部推导的条件。此阶段使用局部 Jacobian 递推，与后来的平均 Jacobian 字典不同。两个实验的规模和数据不能合并。

## 如何复核

双向量部分在 lab/mnist_jlens_sample_routing 下运行 python -B vector_pipeline.py --report-only 重建表图。需要 NumPy、Numba 和 Matplotlib。跳过复测保留封存数据和审计代码，前轮外部权重不作为当前训练依赖。

- [双向量实测](../../lab/mnist_jlens_sample_routing/VECTOR_TABLES.md)
- [同秩跳过复测](../../lab/mnist_jlens_sample_routing/skip_runs/report.md)
- [跳过审计包](../../lab/mnist_jlens_sample_routing/skip_runs/audit.zip)
- [模型](../../lab/mnist_jlens_sample_routing/skip_runs/models.zip)
