# 局部冗余实验与连续推理

直接打开 local_space/index.html，无外部资源。顶部查看第 17 号种子的逐字符路线，下方第二幅动画对比未分路网络在不同干预要求下的局部试删。演示的时间仅用于讲解。原始图像另有 view.gif 与 off.gif。交互页点击矩阵格可以查看移除该组对两区校准位置产生的相对影响。

## 数据和环境

本机 Windows CPU，单 BLAS 线程，CPython 3.14.6，NumPy 2.4.6，SciPy 1.18.0，threadpoolctl 3.6.0。使用相同 CPython 解释器自带的标准库文本。manifest.json 记录模块、SHA256、起点及位置数。数据是小型源码预测任务，不代表通用语言建模能力。文本有固定的大小写和字符归一化规则，见 loc_data.py。压缩包不含标准库和预处理特征文件。版本差异会改变原文、计时与浮点结果。

## 重放顺序

保存原始 local_space 目录的副本，在新的目录内复制代码并新建空白 local_space。训练程序跳过已有模型，表格会追加，请使用干净输出目录。若只需查看报告，解压即可。复现研究按下面顺序串行执行。

    python -B loc_data.py
    python -B loc_train.py F17 H17 L17 G17 R17 H29 F29 R29 G29 L29 L43 R43 G43 F43 H43
    python -B loc_train.py B17 O17 O29 B29 B43 O43
    python -B loc_small.py
    python -B loc_stream.py
    python -B loc_audit.py
    python -B loc_hold.py
    python -B loc_offline.py
    python -B loc_held.py
    python -B loc_held.py --all
    python -B loc_report.py
    python -B loc_check.py

如需再次导出动画，另需 Playwright、Chrome 和 Pillow，运行 python -B loc_export.py --save。报告引用了 protocol.txt 和 README.md，重建前可从原归档复制到新目录。报告论述及动画针对本次结果，另一次测量需重新检查文字结论。

## 核查表

* F 是 384 全宽，L 是 192 活跃且不删除，H 是 128 活跃且保留 192，G 是全局固定 128，S 从第一轮起就是 128。R 用随机引导方向，B 随机分组，O 去掉排序中的交换项。除 S 外均由同样的初始化及第一轮开始。
* train.csv 和 timecurve.csv 分别给出完整时间与逐轮累计秒数。后者没有逐轮测试准确率。主组与额外对照分时运行，协议见 protocol.txt。表内耗时不含所有组共用的特征构建。
* stream.csv 是每次 16,384 步的单字符前向，us 为平均微秒每字符。每个种子取三次中位数，再按种子平均。ms_open 是独立的初始载入成本。changed 不含每个文件第一次载入。bytes_in 仅统计单槽重新填入的专用权重字节，resident 是实时权重数组字节数。hysteresis.csv 是另一轮校准带实验，每组两次交替顺序计时。不要把两项实验的时间拼起来。
* NPZ 是训练检查点，含诊断数据。参数量按训练网络以及折叠后的路由参数统计。loc_stream.py 的 export 会把检查点单独导出为部署所需的 FP32 分区文件，压缩包未重复附带这些可重建文件。
* patch.csv 与 audit.csv 是第 1 轮末使用独立测试字符位置的干预响应，forced.csv 是最终模型强制选路。审计时另行重放校准，保留了第 1 轮输入投影的独立快照。checks.json 记录数值微分与历史状态验证。
* offline.csv、held.csv、all_targets.csv 是追加的离线试删。每例试删时都看到了参考网络和该例指定干预的结果，不能视为部署时预测的删除率。额外验证只换目标或幅度，未把试删名单用于在线计时。
* 参考资料为 Momeni 等 Training of physical neural networks 和 Gurnee 等 Verbalizable Representations Form a Global Workspace in Language Models。原文链接、数学迁移范围与限制见报告末节。

