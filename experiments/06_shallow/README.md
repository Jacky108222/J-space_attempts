# 06　浅层网络早接手与固定小网

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/short_lens/index.html)

## 研究问题

如果只有一个隐藏层或线性瓶颈，早接手是否比直接训练小网划算？

## 怎么做

在宽度 384 的 Adam 主试验中比较全宽、直接小网、不同接手轮次、随机和标签拟合。把完整训练与首次达标时间分开。

## 实测与解释

results.csv 中 full、tiny、J1 分别汇总 10 行，平均测试约 98.13%、98.00%、98.44%，平均总训练约 549、262、467 ms。直接小网是不可省略的基线。

## 结论边界

这里汇总了两种浅层形式。判断某一种结构时要按 d 拆开，不能把 10 行视为完全独立的重复。

## 如何复核

按 seed、d、m 和接手轮次比对。用 total_ms 查完整训练，hit_ms 查达到验证目标的时钟。另看 fold.csv 和 direction.csv 的矩阵合并与方向转移验证。

- [主表](../../lab/short_lens/results.csv)
- [学习曲线](../../lab/short_lens/curves.csv)
- [同宽比较](../../lab/short_lens/matched.csv)
- [计时](../../lab/short_lens/bench.csv)
- [复现包](../../lab/short_lens/materials.zip)
- [原说明](../../lab/short_lens/README.txt)
