# 11　真实邻题与进位边界

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/tri_space/edge.html)

## 研究问题

普通题做对后，当只改变一个个位时，百位能否先不变、再进一？

## 怎么做

三组种子使用相同测试背景。有些路径在训练中显式加入进位题，另一些只看自然输入。六块等维，比较宽度、复习、选权和重构。

## 实测与解释

curve.csv 的 e6 中，全宽普通 F 的三题全对率约 46.12%，同为全宽但额外复习的 B 约 91.79%。训练任务的改变本身贡献很大。

## 结论边界

这里已经把进位样式提供给复习模型。后加的 40 宽度是在看过 32 与 48 后测试的，不能当作独立的最优值验证。

## 如何复核

按种子查看 e6 的 all3 和 acc。速度要用同一次 middle_speed 复测的双方计时，不能跨批次拼接。

- [曲线](../../lab/tri_space/edge/curve.csv)
- [预算曲线](../../lab/tri_space/edge/budget_curve.csv)
- [统一复测](../../lab/tri_space/edge/middle_speed.csv)
- [设计说明](../../lab/tri_space/edge/README.md)
- [复现包](../../lab/tri_space/edge/reproduce.zip)
