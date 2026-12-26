# 五折结果复核指南

本页说明如何在网页端复算关键结果。公开版仅含汇总统计，不支持从逐帧数据重新训练或重抽置信区间。[返回报告](README.md)

## 先检查实验可比性

[每折训练访问](results/fold_summary.csv) 中五行分别对应 M0 到 M4。每行的实际参与更新帧数应等于训练帧数，留出帧访问数为零。训练场景数相加会重复计算，五折留出的场景数相加为 100。[上游设计](protocol.md) 和 [下游设计](downstream.md) 给出了训练条件与比较顺序。

## 复算上游差值

1. 在 [覆盖表](results/coverage.csv) 取 `all` 的原始汽车和行人两行。每行的共同命中、训练内独有、折外独有和两边均漏之和等于真值数。完整未来组 `full` 的共同命中合计为 20,559。
2. 在 [配对表](results/exposure.csv) 取 `full` 和 `macro`。汽车和行人各占一半权重。距离量纲为米，乘 100 可转为厘米。`absolute` 的折外均值减训练内均值为 0.058978 米。`center_term` 加 `motion_term` 复原同一差值。
3. 在 [运动头交叉表](results/sensitivity/head_cross.csv) 取 `full`、`macro` 和 `absolute`。BA 减 AA 与 BB 减 AB 的平均数为 0.043704 米。AB 减 AA 与 BB 减 BA 的平均数为 0.015274 米。相加复原同一差值。交互项为第二个固定头的上游差值减第一个固定头的上游差值。
4. 用 [首选差距表](results/sensitivity/choice_gap.csv) 核对同一行组合下的 `first` 减 `absolute`。首选和最佳候选来自同一个目标、同一组轨迹。

## 复算下游差值

- 主评估 M0 有 [逐种子原始值](results/system/seeds.csv)、[均值](results/system/means.csv) 和 [配对差值](results/system/pairs.csv)。追加的 M2 提供 [逐种子原始值](results/sensitivity/system/seeds.csv)、[均值](results/sensitivity/system/means.csv) 和 [配对差值](results/sensitivity/system/pairs.csv)。
- 表中 `native` 是原生系统评分，`full` 是系统匹配的完整时间窗。固定上游、口径、类别、结构和随机种子后，以 `_oof` 减 `_seen`。三个种子差值取均值。使用 `native_class=macro` 可核对报告表格。同一路的 `_oof`、`_seen` 分别相对原生模型的变化另列，勿混作折外观测收益。
- 在 [权重对比表](results/by_reference.csv) 找到 `full,readout,minADE`。M2 的差值减 M0 的差值约为 +0.0184 米。配对重抽必须对相同验证录制使用相同抽样次数，不能直接相减两个区间的端点。两套模型共享验证数据，详见[追加分析约定](sensitivity.md)。
- 原始类别的完整匹配目标另见 [M0](results/val_raw.csv) 和 [M2](results/sensitivity/val_raw.csv)。系统合并若干车辆类别，因此两个口径的分母不同。

原实验复核了训练帧访问、同种子初始化与顺序、配对目标与监督、评分分母、5,000 次按录制配对重抽以及交叉回放的一致性。在评分程序加入 M2 后重新计算的 M0 五张原始输出表与修改前逐字节一致。所有差值均保留未四舍五入的结果，正文与汇总图为便于阅读做了舍入。
