# 07　深层早退与同深度 MNIST 训练

[总 README](../../README.md)　·　[实验目录](../../index.html)　·　[打开演示或记录](../../lab/same_depth/index.html)

## 研究问题

同样六块深度、同样更新次数下，接手后的完整训练成本如何变化？

## 怎么做

主表比较五组 MNIST 独立六块网络的 full 与 J。另保留深浅分支实验，用来区分共享递推、独立深层残差与普通 ReLU 的早退。

## 实测与解释

主表中普通网络平均训练约 21.85 秒，J 路径 17.11 秒。测试准确率约 97.53% 与 97.44%。要分离缩宽本身的作用，还应检查同终宽的无方向对照。

## 结论边界

样本早退和训练缩宽是两种机制。独立早退表重复引用同一训练时钟，不可把各出口时间累加。

## 如何复核

比较 primary.csv 的 ms 和 acc，复核 controls、no_lens、back_reverse 和 audit。可用 lab/data/mnist 的四份压缩数据。代码包内的路径以解压目录为根。

- [同深度主表](../../lab/same_depth/primary.csv)
- [同宽对照](../../lab/same_depth/no_lens.csv)
- [训练演示](../../lab/same_depth/training.mp4)
- [深浅两支](../../lab/two_paths/index.html)
- [六块记录](../../lab/two_paths/deep.csv)
- [原复核](../../lab/same_depth/README.md)
- [主复现包](../../lab/same_depth/reproduction.zip)
- [深浅复现包](../../lab/two_paths/experiments.zip)
