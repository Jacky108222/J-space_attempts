# 三种冗余 · 2026-12-20

从 tri_space/index.html 开始。它内嵌 11 幕动画，打开即可用。讲义对应 tri_space/math.html 和 output/pdf/J_space_three.pdf。影片为无声字幕 MP4，网页可暂停、选幕、逐步回看。时间轴用于讲解，不代表 CPU 时间。所有速度以 CSV 为准。

## 复现实验

Windows 11，CPython 3.14.6，NumPy 2.4.6，SciPy 1.18.0，threadpoolctl 3.6.0，GCC 16.1.0。OpenBLAS 单线程，训练采用 FP32。编译目标为本机 CPU。运行于共享计算机，未固定 CPU 频率或采集能耗，单次耗时有波动。若 Python 版本变化，请对照文件清单的 SHA256 确认语料是否仍相同。

请在单独的新副本重跑。保留归档目录供查阅。代码同级建立空的 local_space、tri_space 两个目录，复制原始 protocol.txt、extension.txt、README.md 到 tri_space。训练跳过已有模型，某些 CSV 采用追加方式，故不要在已有结果目录再训练。所有数据来自本机 Python 自带标准库，按文件互斥切分，预处理特征文件和编译出来的 DLL 不随压缩包分发。请运行下面命令重建。原始符号在 loc_data.py 中定义。

    python -B loc_data.py
    python -B tri_core.py
    python -B tri_train.py F17 J17 T17 S17 T29 J29 S29 F29 J43 S43 F43 T43 T61 F61 J61 S61 J83 S83 T83 F83 B17 N17 N29 B29 B43 N43 N61 B61 B83 N83
    python -B tri_train.py R83 R61 R43 R29 R17
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -shared tri_engine.c -o tri_space/engine.dll
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -DUSE_ROLLOUT -shared tri_engine.c -o tri_space/generate.dll
    gcc -std=c11 -O3 -march=native -ffp-contract=off -fno-math-errno -fno-trapping-math -ffinite-math-only -fno-signed-zeros -DDIAGONAL -shared tri_engine.c -o tri_space/light.dll
    python -B tri_stream.py
    python -B tri_behavior.py
    python -B tri_audit.py
    python -B tri_audit.py --history
    python -B tri_explain.py
    python -B tri_large.py
    python -B tri_large.py --time
    python -B tri_light.py
    python -B tri_matched.py

复核第一轮时使用了单独的重放。导出需要 Matplotlib、Playwright、Chrome、PyMuPDF、Pillow、opencv-python 和 Poppler。报告中的解释、示例与取舍对应归档输出，其他环境需要对照新结果修订。

    python -B tri_math.py
    python -B tri_view.py
    python -B tri_export.py --save
    python -B tri_bundle.py

## 读表

- train.csv 记录 35 次小语料完整训练，curve.csv 为累计时间。learning.csv 为种子 17 的独立重放，ep=1 的 after=1 是接手瞬间。F 全宽，S 直接小网络，J 先宽后窄，T 持续合并，B 在同一后缀内乱序合并，R 为 T 末轮恢复，N 只按自然响应选取与重构。N 预先获知 J 的宽度，仍有校准诊断开销。R 和 N、B 是追加对照，分批运行。
- pilot.csv 为探索用种子 991。search.csv 是实际选宽，widths.csv 是事后重放全部候选，limits.csv 是不同容差的离线灵敏度。transfer.csv 不同于训练命名，此表 R 表示随机名单，cut 表示未重写权重。err 为整体响应相对二范数，pass1 为逐项通过，allpass 是逐例全部通过且保住首选和 5% 分数容差。
- timing.csv 记录 270 次 32,768 步原生连续测试。Z 表示精确跳过零项，C 表示带完整门控的缓存。copy、linear、guard、shadow、small、big 均基于 RZ，默认 128 槽。small 为 32，big 为 512。hit 只计接受复用；fallback 是匹配后回退的比例。mac 为粗算，不含比较、非线性及其它开销。bytes 包括权重和额外常量及缓存，排除临时张量与计时采集数组。compile.csv 为一次性构造修正与风险表的独立计时及原生与批量前向对照。light.csv 另行换序复测对角风险近似。free.csv 是 64 字符起点 + 256 步贪心生成；paired_hits.csv 与 causal.csv 是固定命中集的干预审计。
- large.csv、large_curve.csv、large_search.csv、large_time.csv、matched.csv 为放大语料后的独立运行。宽度、训练规模和时间逐行记录。三组主训练轮换顺序；matched 是在知道终宽后追加的完整独立训练。采样范围详见 local_space/manifest.json、newfiles.json 与 large_files.json。
- birth、handoff、motion 三份 JSON 对应演示的具体输入。磁盘中的训练检查点按层次存为 arr_0、arr_1 等。压缩包保留训练权重以及动画所需的所有数据。过程中的大体积缓存轨迹可由 tri_stream.py 重建。
- 时间统一按各种子均值的比计算；推理各策略每种子内先取三次计时中位数。理论和文献引用详见数学讲义。所有“通过”都以该页具体指标定义为准。

## 追加审计和引导子空间

两套训练语料分别按新的 5 个与 3 个检查点种子测量。追加算子沿用前述数据，两次报告不能相加当成独立重复。tri_space/regions.html 可切换双方向和字符表，查看同一步的 96 个贡献。region_demo.mp4 是前 4 个命中的交替慢放。完整原始数据在 routing.json。两段视频独立提供，压缩包内含完整 HTML 以及视频导出代码。

第一次配对重放 repeat.csv 的第一笔墙钟跨越长时间系统停顿。整批仅作权重重现，计时不用。pair.csv 为新配对，使用 Windows 的 QueryUnbiasedInterruptTime 和进程时间诊断停顿。ablate.csv 比较相同分组数量、六轮更新和终宽下的排序、随机及无 J 先验小网。实验编号见 ablation_protocol.txt。R 重放要求和原权重逐元素相同。绝对时间请限于同一轮表内比较。

在前面主实验命令之后，生成图表之前，按顺序执行下列命令。Windows 原生分组核由 tri_native.py 从固定的 tri_engine.c 生成。原生内核参数为内部约定，勿传入未知数据。tri_repeat.py 可复核同样的检查点，原实验的系统停顿没有必要复现。

    python -B tri_repeat.py
    python -B tri_pair.py
    python -B tri_native.py
    python -B tri_region.py --quick
    python -B tri_region.py
    python -B tri_ablate.py
    python -B tri_supp.py
    python -B tri_math.py
    python -B tri_view.py
    python -B tri_export.py --save
    python -B tri_preview.py --save
    python -B tri_review.py

region.csv 记录 216 次含选择器的原生在线计时。每次 CPU 时间还包括 Python 到 C 的调用准备，仅供检查。us 对应与主表相同的原生核口径。bytes 仅指额外常量和缓存，net 指参数。rmse 以无门控共同命中为分母，带门控的行改变了锚点和回退集合，所以不能按同样的局部代理误差解释。region_free.csv 记录实际生成的整段一致率。region_cause.csv 记录同锚点、固定路由下的全目标交换。误差表汇总的是各种子内的指标均值，不是将分子分母跨模型拼接。tangent、mid1、mid4 额外执行真网络，只用于误差诊断。

校准样本 1,024 个。global 为全局表，axes 为两个 J 方向，random 为两条固定随机方向，lookup 为按当前字符的导数组，randkey 为均衡字符数的随机表。guard 和 guard4 分别是全局和分区的对角门。它们与主实验 256 样本、完整矩阵的 guard 不同。输入位置按文件独立重置。精确键命中才允许读取旧值。对角门在首选改变率上有改善，仍无等价保证。所有指标在两套既有数据上探索，不进行显著性或泛化宣称。


## 逐层回放

打开 origin.html 可以看 12 幕演示。第 7 幕下方用滑杆选取累计到的具体位置。第 10 幕的折叠表可以检查六个块每个单元的编号、读入和写回变化。origin_map.png 是一页总图。origin_data.json 由种子 17 的 R 重放生成，序号从 0 开始，网页上从 1 开始。主角是首轮后选宽组第一个令目标分差增加的输入。选择第 49 项是因为这次交换在该项的改变量最大。第 247 号是保留集合内对第 49 项绝对写回贡献最大的单元。部署时依旧使用紧凑网络。所有 MP4 独立存放。

    python -B tri_origin.py
    python -B tri_origin_build.py
    python -B tri_origin_render.py --save
    python -B tri_poster.py
    python -B tri_review.py

以上为补充步骤，放在主实验的 tri_view.py 之后。最后的归档检查 tri_review.py 只需在主实验和本次演示都生成后执行一次。

## J-lens 读出与 J-space 非负分解

打开 jspace.html。新版五幕使用 tri_cones.py、tri_cone_check.py、tri_cone_view.py、tri_cone_render.py 和 tri_cone.html。浏览器中的 336 种不同状态来自 4 个训练时刻、7 个观察点、12 条输入。第一个为旧片中的选宽样本，另 11 个是预先按固定间隔选取的测试位置。最终汇总的每个模型使用相同的 128 个测试位置，5 个模型种子。第一轮只做模型内因果分析，交接后的两个新候选仅测试当时的重构。不将它们的效果、代价写回旧六轮训练。

在新副本中，先按上文生成数据和检查点。运行以下四步。两个实验脚本会拒绝覆盖已有的同名 CSV。重建网页只需第三步。所有网页均可离线播放，论文链接指向用户提供的本机源文件。独立视频 jspace.mp4 的生成需要执行第四步。所有演示重建完成后执行 tri_review.py。

    python -B -u tri_cones.py
    python -B -u tri_cone_check.py
    python -B -u tri_cone_view.py
    python -B -u tri_cone_render.py --save

cone_layers.csv 是逐层成分的几何和响应，share 为选中分量平方范数占比，read 和 logit 为读出和最终首选的一致率，flip 为去掉所选分量引起的首选变化率，rand 为随机对照的变化率，restore 是同层加回后的数值偏差。cone_labels.csv 在起点用真实标签区分移除与只留，rnd 为匹配几何幅度的移除。cone_choice.csv 保存同宽筛选重构实验，err 为 47 目标分差误差，cone 为去掉所选分量后的中心化分数响应误差，replace 是六块中入选名单相对 N 的新增数。N、list、fit、J 分别为自然项、只换名单、只换重构和原有交换方案。cone 与 sham 均使用下游 J 参与评分，比较稀疏移除与几何匹配的随机移除。cone_trace.json、cone_choice_trace.json 保存演示用真实数值。严谨定义、实验条件和限制写在 jspace.html 末尾。


## 六轮续篇，稀疏 J-space 对选权的贡献

打开 six.html。页面含 112 秒动画、六块名单、可换横轴的曲线、估计量定义与计算过程、逐种子结果及数据链接。影片 six.mp4 单独保留在工作区。完整网络 F、直接小网 S、自然筛选 N、稀疏移除 C、随机 P、有符号交换 J、混合 H、早接手 E 与自选宽度 A 的定义见页面。研究数据来自上面的 16 个 Python 训练文件与 8 个前期已经考察过的测试文件。没有另外锁定新测试集。不能把六层当作独立种子。每块保留数均值只用于汇总，每个实际模型均为整数。

新副本先按旧实验说明准备 trainX、new.npz、原 F/S/N/J 五组存档、cone_choice.csv 和 engine.dll，复制 six_plan.txt。恢复全部已有 six_*.csv 而缺少临时快照时不要在该目录重算，另建新目录生成。训练脚本支持在单一正常完成的模型之间续跑，CSV 写入中断后须先核实最后一条记录。完整训练会在 tmp/tri_six 创建中间快照，归档保留 45 个终态和动画的必要细节，未打包中间快照。计时按顺序单独运行。

    python -B -X utf8 -u tri_six.py
    python -B -X utf8 -u tri_six_eval.py
    python -B -X utf8 -u tri_six_probe.py
    python -B -X utf8 tri_six_detail.py
    python -B -X utf8 tri_six_check.py
    python -B -X utf8 tri_six_view.py
    python -B -X utf8 tri_six_render.py --save

已有归档可直接运行后面三条。网页不依赖 Python、网络或外部脚本。导片需要本机 Chrome、Playwright、Pillow 与 OpenCV。计时结果用当次机器数据，完全复现实验不要求浮点末位或墙钟恒定。主训练交接采用全量 Jacobian，分段计算是独立基准。six_tile.csv 的 size=0 表示全部 448 个位置，product 是一个矩阵乘积的字节数。观察到的结果为 4 个位置一段时从 609.35 降至 495.29 毫秒，五组方向和输出最大元素差均为 0。

six_curve.csv 每个种子包含交接前后时间点，switch=1 表示尚未再更新的交接后。six_causal.csv 比较相同步的全宽状态输入各后缀，six_own.csv 使用各网自己的起点。six_stream.csv 的 sparse=1 仅在实际写回时跳过零激活。six_disagree.csv 和 six_negative.csv 为后续探索，共 300 条逐块整组消融记录。added 指待检方案相对基准独有，lost 指基准独有。前一个表的基准为 N，后一个为 baseline 列。所有方案使用同一批独立于校准的 128 个位置，全部 47 个其他目标。双长度随机对照保留下游读出增益，不能单独识别字典的全部因果贡献。

新模板沿用 tri_cone.html 的配色、工具函数及布局。six_detail.json 保存可手算的原始数，输入编号 1578 对应训练数组索引 1577，字符编码从 0 开始，方向索引 8 是 i，索引 36 是加号。图中神经元与状态维从 1 开始编号，数组从 0 开始。原始的 448 个偏导按训练实现的 FP32 顺序取均值，动画展示至三位小数。
