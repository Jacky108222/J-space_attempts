# 理论与手算资料

[通用推导](J_LENS_GENERAL.md)从隐藏状态、读出分数和目标差值开始。[稀疏重构](JSPACE_THEORY.md)在阻尼波形九分类中检查 A2 到线性输出的答案保持条件，最后另列小型手写数字的早退对照。[历史讲义](J_space_lecture.pdf)用于理解早期推导，不替代新任务的实测数据。

要检验“投影后分数仍相同”，先确认下一层是线性读出，再检查原始分数或减去类别均值后的分数有何差异。如果后面仍有非线性，进一步检查方向变化是否改变 ReLU 开关。可在本目录查看 [计算脚本](jspace_theory.py) 和 [数字对照](jspace-digits-results.json)。另见 [系数交换审核](../experiments/03_swap/README.md) 与 [主实验推导](../lab/tri_space/pulse/README.md)。

这里的低秩基底仅用于历史对照，不能将低维重构误差本身解释成因果检验。
