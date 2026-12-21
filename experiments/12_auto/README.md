# 12　自动接手与实测选宽

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/tri_space/auto.html)

## 研究问题

不预先指定 48 个单元，能否决定在哪一轮接手、每块留下多少？

## 怎么做

在候选轮检查触发规则，按真实校准时间试宽，保留每项候选和失败结果。H 第一轮末固定 40，J 自动搜索，P 和 D 借用 J 形状。

## 实测与解释

四组主表中，自动路径 J 的三题全对率约 89.44%，训练约 8.21 秒。相同复习的全宽 B 为 98.25%，训练约 14.57 秒。普通全宽 F 只有 56.03%，不能忽略复习差异。

## 结论边界

计时本身参与搜索，CPU 波动会改变层宽。P 和 D 没有重复承担 J 的搜索费。优化目标和候选步长仍由实验者指定。

## 如何复核

先读每一折的 epoch、widths、select，再看两轮 us。需要查看未入选候选时，解压后在模型 JSON 的 details.grid 中检查。

- [主表](../../lab/tri_space/auto/scores.csv)
- [首次与反序测速](../../lab/tri_space/auto/speed.csv)
- [组合](../../lab/tri_space/auto/mixscore.csv)
- [原说明](../../lab/tri_space/auto/README.md)
- [复现包](../../lab/tri_space/auto/reproduce.zip)
