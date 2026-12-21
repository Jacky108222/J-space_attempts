# 实验代码工作区

[回到研究目录](../README.md)　·　[主报告](tri_space/pulse.html)　·　[完整复算顺序](tri_space/pulse/README.md)

|文件|作用|
|---|---|
|tri_pulse.py|主试验的首轮选择、普通训练和复习|
|tri_pulse_eval.py|完整性断言、稠密与跳零时钟、曲线和等量清零|
|tri_pulse_causal.py|七处几何移植、神经元示例|
|tri_pulse_follow.py|额外两折、正反两种选权顺序|
|tri_pulse_evolution.py|固定样本跨轮复核|
|tri_pulse_check.py 与 tri_verify_math.py|独立枚举与双精度复算|
|tri_pulse_report.py 与 tri_pulse_view.html|从本地表格生成报告，模板不能直接浏览|
|tri_pulse_render.py|展示图、动画和界面检查|
|tri_pulse_pack.py|原研究的封包脚本，供研究副本中另行封装|

tri_space 下的 HTML 为离线成品，源码和 CSV 用相对路径组织。当前研究已有全部原始权重和脚本，不重复存放同内容的 evidence.zip。早期脚本和权重按专题留在相应的复现包里。各版的计时环境、样本划分和评分定义可能不同，不能把某一版训练时间与另一版推理结果拼起来。

来自历史项目的原始说明保留其原始打包步骤。优先查看 [专题索引](../README.md) 获取本目录中的实际位置。模型 ID、训练计划和附加实验分别由 tri_pulse 开头的脚本与 Markdown 文件定义。数据集仅保留复现所用的四份 MNIST 压缩文件。
