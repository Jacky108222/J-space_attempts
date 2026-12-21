# 03　系数交换、可逆性与因果审核

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](J_space_commute.html)

## 研究问题

同一个系数排列做两次能否复原，与改变分类或保持网络函数有什么区别？

## 怎么做

把隐藏状态分解为指定方向上的坐标和剩余量，显式保留剩余量。核对两次交换、坐标误差、长度和条件数，再看不同深度的输出、梯度与闭合误差。

## 实测与解释

复原、保长、改变目标分数分别有各自的检验列。非正交方向的坐标置换不必保长。读出可以受干预改变，仍不足以推出该方向对自然任务不可替代。

## 结论边界

优先比较等长度错配方向和真实邻题。旧实验中的交换约定与后续非负稀疏重构分开解读。

## 如何复核

先按 seed 和 epoch 对齐检查点。看 checks_invol、checks_norm、checks_coeff 三列，再对照 closure.csv 中的预测一致率与梯度误差。闭合部分仅保留审核报告和原表。

- [算子原表](commute.csv)
- [推导](output/pdf/J_space_commute.pdf)
- [交换复算脚本](J_space_commute_replay.zip)
- [闭合审核](J_space_verification.html)
- [闭合原表](verification_run/closure.csv)
- [独立复核](../../lab/tri_space/recheck.html)
