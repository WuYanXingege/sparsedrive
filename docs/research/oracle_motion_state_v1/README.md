# OMSIA-V1 · 感知运动状态信息增量与未来轨迹预测潜力分析

**DETECTION_COVERAGE_PRIORITY**。在本次冻结接口内，位置是最有用的特权输入，但全部理想状态相对普通残差 R 的宏 EPA 只提高 0.000908。两类未命中的首要限制均为缺少合法当前中心。唯一建议是研究运动预测辅助的目标检测与持续感知。

完成八组 × 两个 seed 的轻量训练，A0、R0、R1 与 16 个头同流评测，另完成 72 组冻结干预。未触发额外历史训练，未启动下一代网络。完整官方 nuScenes val 的 150 场景、6019 帧、18 录制已参与项目决策，属于开发验证。所有带特权的结果只衡量给定诊断网络、训练预算、输入接口和数据覆盖条件下的经验增量。

[预注册提交](https://github.com/WuYanXingege/sparsedrive/commit/c71216e55390d5bb2bc4147980ec751040336d85) · [协议](protocol.md) · [完整数值表与区间](tables.md) · [研究决定与数学建议](research_decision.md) · [结论](conclusion.md)

## 主要发现

表中为两个 seed 分别配对后取均值，误差负值为改善。原生 EPA 使用类合并和原贪心规则，共同 minFDE 用严格 car 和 pedestrian 的完整 12 步目标。

|比较|宏 EPA|车 minFDE m|人 minFDE m|
|---|---:|---:|---:|
|P−C|+0.000857|−0.014466|−0.016511|
|V−C|+0.000085|−0.000101|−0.000443|
|H−C|0.000000|−0.000045|−0.000010|
|PV−C|+0.001143|−0.013756|−0.016781|
|PVH−C|+0.001069|−0.013415|−0.016476|
|PVH−PV|−0.000074|+0.000341|+0.000306|
|PVH−R|+0.000908|−0.011796|−0.016985|

本流 A0/R0/R1 宏 EPA 为 0.441335/0.443759/0.443659，与上一轮 UPM 的 0.442467/0.445125/0.444984 有差别。跨流偏移的具体来源未分离，不能跨轮配对。本流固定输出哈希和原生评分重放均通过。两类全部未命中中 71.95%/56.35% 没有合法中心。PVH 相对 C 净增 97/21 次命中。检测覆盖缺口远大于这里观察到的状态修正量。

## 证据索引

- [数据流](data_flow.md)、[状态来源](oracle_definition.md)、[因果审计](causality_audit.md)、[网络](architecture.md)、[训练](training_summary.md)、[覆盖](oracle_coverage.csv)
- [原生与共同目标](metrics_full_val.csv)、[配对差](factorial_effects.csv)、[逐录制计数](native_log_counts.csv)、[Shapley 与交互](shapley_contributions.csv)、[分层](complex_scene_results.csv)
- [历史与质量退化](history_information_analysis.md)、[原生瓶颈](epa_bottleneck_decomposition.md)、[自动筛选](screen.json)
- [复核命令](reproduction.md)、[资源](resource_summary.json)、[资产、摘要与运行清单](experiment_manifest.json)

## 科研图

![实验设计](figures/01_design.png)
![数据通路](figures/02_flow.png)
![宏 EPA 增量](figures/03_epa.png)
![信息贡献](figures/04_shapley.png)
![共同轨迹误差](figures/05_errors.png)
![全程失败转移](figures/06_mr.png)
![噪声敏感性](figures/07_noise.png)
![转向实例](figures/08_cases.png)
![感知误差分层](figures/09_bins.png)
![决策](figures/10_decision.png)
