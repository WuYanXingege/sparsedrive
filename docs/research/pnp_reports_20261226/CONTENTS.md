# 报告、方法与统计附录
[回到研究首页](README.md) · [按科学问题阅读](GUIDE.md)

## 12 月 26 至 27 日 · 端到端网络和训练公平性

### [用同一份视觉证据更新目标、身份和多种未来](PnP_Scene_Network_20261226/README.md)

- [新观测能帮助选路线，能否也帮助生成更准的路线？](PnP_Scene_Network_20261226/campaign/README.md)　`campaign/README.md`
- [为什么“现在认出了分支”仍可能对未来没有帮助](PnP_Scene_Network_20261226/campaign/identification.md)　`campaign/identification.md`
- [联合 PnP 训练协议　2026-12-26](PnP_Scene_Network_20261226/campaign/protocol.md)　`campaign/protocol.md`
- [保留原生时序感知后，分支证据能否改善全程轨迹](PnP_Scene_Network_20261226/campaign/protocol15.md)　`campaign/protocol15.md`
- [复算指南](PnP_Scene_Network_20261226/campaign/reproduce.md)　`campaign/reproduce.md`
- [观测能否改变整条路线](PnP_Scene_Network_20261226/campaign/revision.md)　`campaign/revision.md`
- [训练时见过的场景，会让运动预测低估感知误差吗？](PnP_Scene_Network_20261226/crossfit/README.md)　`crossfit/README.md`
- [一次完整的研究决策](PnP_Scene_Network_20261226/crossfit/decision_rules.md)　`crossfit/decision_rules.md`
- [配对轨迹的误差分解](PnP_Scene_Network_20261226/crossfit/decomposition.md)　`crossfit/decomposition.md`
- [下游对照补充约定](PnP_Scene_Network_20261226/crossfit/downstream.md)　`crossfit/downstream.md`
- [训练内误差与折外误差能否改变预测泛化](PnP_Scene_Network_20261226/crossfit/protocol.md)　`crossfit/protocol.md`
- [五折结果复核指南](PnP_Scene_Network_20261226/crossfit/reproduce.md)　`crossfit/reproduce.md`
- [一次追加的权重敏感性和机制检查](PnP_Scene_Network_20261226/crossfit/sensitivity.md)　`crossfit/sensitivity.md`
- [相同图像信息下，显式道路方向能否减少轨迹预测误差？](PnP_Scene_Network_20261226/directional/README.md)　`directional/README.md`
- [有向道路表征能否降低感知误差向运动预测的传播](PnP_Scene_Network_20261226/directional/protocol.md)　`directional/protocol.md`
- [四组道路表征的复核顺序](PnP_Scene_Network_20261226/directional/reproduce.md)　`directional/reproduce.md`
- [实现、运行和核验记录](PnP_Scene_Network_20261226/engineering.md)　`engineering.md`
- [同一个目标的六种未来，如何共同解释一份观测？](PnP_Scene_Network_20261226/mechanism.md)　`mechanism.md`
- [感知误差如何传给轨迹预测，先解决训练和评价的可比性](PnP_Scene_Network_20261226/motion_evidence/README.md)　`motion_evidence/README.md`
- [自然序列与两种单向传播压力](PnP_Scene_Network_20261226/motion_evidence/collection.md)　`motion_evidence/collection.md`
- [从目标的时间导数到车人到达顺序](PnP_Scene_Network_20261226/motion_evidence/design.md)　`motion_evidence/design.md`
- [公平性核查与追加对照](PnP_Scene_Network_20261226/motion_evidence/fairness.md)　`motion_evidence/fairness.md`
- [一个单帧外推偏差，两种来源](PnP_Scene_Network_20261226/motion_evidence/identification.md)　`motion_evidence/identification.md`
- [多帧运动估计与车人交互，第一次对照](PnP_Scene_Network_20261226/motion_evidence/protocol.md)　`motion_evidence/protocol.md`
- [复算与在线使用](PnP_Scene_Network_20261226/motion_evidence/reproduce.md)　`motion_evidence/reproduce.md`
- [不改变主组的三个核查](PnP_Scene_Network_20261226/motion_evidence/supplement.md)　`motion_evidence/supplement.md`
- [第二轮只回答一个问题](PnP_Scene_Network_20261226/motion_evidence/transport_plan.md)　`motion_evidence/transport_plan.md`
- [目标定位更准，为什么运动反而估错了？](PnP_Scene_Network_20261226/propagation/README.md)　`propagation/README.md`
- [让目标对齐保留真实运动](PnP_Scene_Network_20261226/propagation/design.md)　`propagation/design.md`
- [一次决定是否应重做视觉聚合的反事实实验](PnP_Scene_Network_20261226/propagation/protocol.md)　`propagation/protocol.md`
- [复算与证据边界](PnP_Scene_Network_20261226/propagation/reproduce.md)　`propagation/reproduce.md`
- [给周车预测建立共享的有向道路表征](PnP_Scene_Network_20261226/representation/README.md)　`representation/README.md`
- [为什么要在取图像特征前分配位置](PnP_Scene_Network_20261226/representation/mechanism.md)　`representation/mechanism.md`
- [相机特征能否表达窗口外的有向道路](PnP_Scene_Network_20261226/representation/probe_protocol.md)　`representation/probe_protocol.md`
- [一次架构比较的约定](PnP_Scene_Network_20261226/representation/protocol.md)　`representation/protocol.md`
- [本地复算](PnP_Scene_Network_20261226/representation/reproduce.md)　`representation/reproduce.md`
- [空间范围诊断](PnP_Scene_Network_20261226/representation/spatial_protocol.md)　`representation/spatial_protocol.md`

**图和简报**　[architecture.pdf](PnP_Scene_Network_20261226/architecture.pdf) · [architecture.svg](PnP_Scene_Network_20261226/architecture.svg) · [campaign/PnP_findings.pdf](PnP_Scene_Network_20261226/campaign/PnP_findings.pdf) · [campaign/mechanism15.pdf](PnP_Scene_Network_20261226/campaign/mechanism15.pdf) · [campaign/mechanism15.svg](PnP_Scene_Network_20261226/campaign/mechanism15.svg) · [crossfit/paired_effects.pdf](PnP_Scene_Network_20261226/crossfit/paired_effects.pdf) · [crossfit/paired_effects.svg](PnP_Scene_Network_20261226/crossfit/paired_effects.svg) · [directional/road_design.pdf](PnP_Scene_Network_20261226/directional/road_design.pdf) · [directional/road_design.svg](PnP_Scene_Network_20261226/directional/road_design.svg) · [directional/road_effects.pdf](PnP_Scene_Network_20261226/directional/road_effects.pdf) · [directional/road_effects.svg](PnP_Scene_Network_20261226/directional/road_effects.svg) · [motion_evidence/PnP_review.pdf](PnP_Scene_Network_20261226/motion_evidence/PnP_review.pdf) · [motion_evidence/architecture.pdf](PnP_Scene_Network_20261226/motion_evidence/architecture.pdf) · [motion_evidence/architecture.svg](PnP_Scene_Network_20261226/motion_evidence/architecture.svg) · [motion_evidence/evidence.pdf](PnP_Scene_Network_20261226/motion_evidence/evidence.pdf) · [motion_evidence/evidence.svg](PnP_Scene_Network_20261226/motion_evidence/evidence.svg) · [propagation/propagation.pdf](PnP_Scene_Network_20261226/propagation/propagation.pdf) · [propagation/propagation.svg](PnP_Scene_Network_20261226/propagation/propagation.svg)

**汇总表**　[campaign/results/epa_cf_pairs.csv](PnP_Scene_Network_20261226/campaign/results/epa_cf_pairs.csv) · [campaign/results/epa_common.csv](PnP_Scene_Network_20261226/campaign/results/epa_common.csv) · [campaign/results/epa_pairs.csv](PnP_Scene_Network_20261226/campaign/results/epa_pairs.csv) · [campaign/results/revision_pairs.csv](PnP_Scene_Network_20261226/campaign/results/revision_pairs.csv) · [crossfit/results/by_reference.csv](PnP_Scene_Network_20261226/crossfit/results/by_reference.csv) · [crossfit/results/choice_effect.csv](PnP_Scene_Network_20261226/crossfit/results/choice_effect.csv) · [crossfit/results/coverage.csv](PnP_Scene_Network_20261226/crossfit/results/coverage.csv) · [crossfit/results/exposure.csv](PnP_Scene_Network_20261226/crossfit/results/exposure.csv) · [crossfit/results/fit_check.csv](PnP_Scene_Network_20261226/crossfit/results/fit_check.csv) · [crossfit/results/fold_summary.csv](PnP_Scene_Network_20261226/crossfit/results/fold_summary.csv) · [crossfit/results/gap.csv](PnP_Scene_Network_20261226/crossfit/results/gap.csv) · [crossfit/results/head_interaction.csv](PnP_Scene_Network_20261226/crossfit/results/head_interaction.csv) · [crossfit/results/previous_gap.csv](PnP_Scene_Network_20261226/crossfit/results/previous_gap.csv) · [crossfit/results/previous_runs.csv](PnP_Scene_Network_20261226/crossfit/results/previous_runs.csv) · [crossfit/results/sensitivity/choice_gap.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/choice_gap.csv) · [crossfit/results/sensitivity/head_cross.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/head_cross.csv) · [crossfit/results/sensitivity/system/means.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/system/means.csv) · [crossfit/results/sensitivity/system/pairs.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/system/pairs.csv) · [crossfit/results/sensitivity/system/seeds.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/system/seeds.csv) · [crossfit/results/sensitivity/val_raw.csv](PnP_Scene_Network_20261226/crossfit/results/sensitivity/val_raw.csv) · [crossfit/results/system/means.csv](PnP_Scene_Network_20261226/crossfit/results/system/means.csv) · [crossfit/results/system/pairs.csv](PnP_Scene_Network_20261226/crossfit/results/system/pairs.csv) · [crossfit/results/system/seeds.csv](PnP_Scene_Network_20261226/crossfit/results/system/seeds.csv) · [crossfit/results/val_raw.csv](PnP_Scene_Network_20261226/crossfit/results/val_raw.csv) · [directional/results/capture_summary.csv](PnP_Scene_Network_20261226/directional/results/capture_summary.csv) · [directional/results/denominators.csv](PnP_Scene_Network_20261226/directional/results/denominators.csv) · [directional/results/fit.csv](PnP_Scene_Network_20261226/directional/results/fit.csv) · [directional/results/live.csv](PnP_Scene_Network_20261226/directional/results/live.csv) · [directional/results/pressure/coverage.csv](PnP_Scene_Network_20261226/directional/results/pressure/coverage.csv) · [directional/results/pressure/means.csv](PnP_Scene_Network_20261226/directional/results/pressure/means.csv) · [directional/results/pressure/pairs.csv](PnP_Scene_Network_20261226/directional/results/pressure/pairs.csv) · [directional/results/pressure/retention.csv](PnP_Scene_Network_20261226/directional/results/pressure/retention.csv) · [directional/results/pressure/upstream.csv](PnP_Scene_Network_20261226/directional/results/pressure/upstream.csv) · [directional/results/reversal.csv](PnP_Scene_Network_20261226/directional/results/reversal.csv) · [directional/results/system/means.csv](PnP_Scene_Network_20261226/directional/results/system/means.csv) · [directional/results/system/pairs.csv](PnP_Scene_Network_20261226/directional/results/system/pairs.csv) · [directional/results/system/seeds.csv](PnP_Scene_Network_20261226/directional/results/system/seeds.csv) · [motion_evidence/results/gap.csv](PnP_Scene_Network_20261226/motion_evidence/results/gap.csv) · [motion_evidence/results/gap_strata.csv](PnP_Scene_Network_20261226/motion_evidence/results/gap_strata.csv) · [motion_evidence/results/partition.csv](PnP_Scene_Network_20261226/motion_evidence/results/partition.csv) · [motion_evidence/results/transport/system_means.csv](PnP_Scene_Network_20261226/motion_evidence/results/transport/system_means.csv) · [motion_evidence/results/transport/system_pairs.csv](PnP_Scene_Network_20261226/motion_evidence/results/transport/system_pairs.csv) · [motion_evidence/results/transport/within.csv](PnP_Scene_Network_20261226/motion_evidence/results/transport/within.csv) · [propagation/results/contrasts.csv](PnP_Scene_Network_20261226/propagation/results/contrasts.csv) · [propagation/results/means.csv](PnP_Scene_Network_20261226/propagation/results/means.csv) · [representation/results/paired.csv](PnP_Scene_Network_20261226/representation/results/paired.csv) · [representation/results/seeds.csv](PnP_Scene_Network_20261226/representation/results/seeds.csv)

## 12 月 25 日 · 运动分解与跨场景验证

### [什么时候该纠正取图方向？](PnP_Alignment_Decision_20261225/README.md)

- [解释分析的限定](PnP_Alignment_Decision_20261225/diagnostic_plan.md)　`diagnostic_plan.md`
- [PnP-B-261225-012 ｜锁定配准决策检验](PnP_Alignment_Decision_20261225/protocol.md)　`protocol.md`
- [实验 012 的复算入口](PnP_Alignment_Decision_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[results/can_common_paired_val.csv](PnP_Alignment_Decision_20261225/results/can_common_paired_val.csv) · [results/can_common_val.csv](PnP_Alignment_Decision_20261225/results/can_common_val.csv) · [results/direction_val.csv](PnP_Alignment_Decision_20261225/results/direction_val.csv) · [results/domain_shift.csv](PnP_Alignment_Decision_20261225/results/domain_shift.csv)

### [能否在预测当下区分方向错误和步长错误？](PnP_Conditional_Information_20261225/README.md)

- [事后追加的等时长对照](PnP_Conditional_Information_20261225/delayed_plan.md)　`delayed_plan.md`
- [主试验结束后的定向测量](PnP_Conditional_Information_20261225/history_plan.md)　`history_plan.md`
- [开发录制上的条件信息检验 · PnP-B-261225-006](PnP_Conditional_Information_20261225/protocol.md)　`protocol.md`
- [核验与恢复](PnP_Conditional_Information_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[results/coverage.csv](PnP_Conditional_Information_20261225/results/coverage.csv) · [results/delay_paired.csv](PnP_Conditional_Information_20261225/results/delay_paired.csv) · [results/means.csv](PnP_Conditional_Information_20261225/results/means.csv) · [results/paired.csv](PnP_Conditional_Information_20261225/results/paired.csv) · [results/scores.csv](PnP_Conditional_Information_20261225/results/scores.csv) · [results/uncertainty.csv](PnP_Conditional_Information_20261225/results/uncertainty.csv)

### [起点估近时，后半段位移也容易估短吗？](PnP_Independence_20261225/README.md)

- [先冻结独立复核方案，再做现有资料的探索性检查](PnP_Independence_20261225/plan.md)　`plan.md`
- [如何核查结果](PnP_Independence_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[reports/upper_bound.csv](PnP_Independence_20261225/reports/upper_bound.csv)

### [有限的六条轨迹，该给定位误差留几个名额？](PnP_Joint_Origin_Motion_20261225/README.md)

- [第二阶段设计](PnP_Joint_Origin_Motion_20261225/geometry_plan.md)　`geometry_plan.md`
- [从车辆方位到六个位置与运动假设](PnP_Joint_Origin_Motion_20261225/method.md)　`method.md`
- [初始设计 · 2026-12-25](PnP_Joint_Origin_Motion_20261225/plan.md)　`plan.md`
- [接口与复现](PnP_Joint_Origin_Motion_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[results/groups.csv](PnP_Joint_Origin_Motion_20261225/results/groups.csv) · [results/native_geometry.csv](PnP_Joint_Origin_Motion_20261225/results/native_geometry.csv) · [results/native_mean.csv](PnP_Joint_Origin_Motion_20261225/results/native_mean.csv) · [results/native_scores.csv](PnP_Joint_Origin_Motion_20261225/results/native_scores.csv) · [results/paired.csv](PnP_Joint_Origin_Motion_20261225/results/paired.csv)

### [检测和跟踪稳定后，六条轨迹为什么仍然全漏？](PnP_Motion_Audit_20261225/README.md)

- [去掉地图路线选择对原第一名的依赖](PnP_Motion_Audit_20261225/counter_plan.md)　`counter_plan.md`
- [固定六条候选时，改时有用还是删错了一条](PnP_Motion_Audit_20261225/deletion_plan.md)　`deletion_plan.md`
- [预测时已经能看到哪些线索？](PnP_Motion_Audit_20261225/evidence.md)　`evidence.md`
- [同一个槽位，分别替换几何和进度](PnP_Motion_Audit_20261225/factor_plan.md)　`factor_plan.md`
- [追加检验，当前道路信息有没有可用的转弯路线](PnP_Motion_Audit_20261225/map_plan.md)　`map_plan.md`
- [在原路线换速度的反证](PnP_Motion_Audit_20261225/pace_plan.md)　`pace_plan.md`
- [追加核验，车辆转向的失配来自哪里](PnP_Motion_Audit_20261225/path_plan.md)　`path_plan.md`
- [固定感知条件后，哪些未来仍然预测失败](PnP_Motion_Audit_20261225/plan.md)　`plan.md`
- [复核顺序与适用范围](PnP_Motion_Audit_20261225/reproduce.md)　`reproduce.md`
- [检测特征对照的固定细节](PnP_Motion_Audit_20261225/retrieval.md)　`retrieval.md`
- [地图候选的净收益复核](PnP_Motion_Audit_20261225/route_audit.md)　`route_audit.md`

### [当前定位更准，六秒预测能否稳定少漏？](PnP_Range_Intervention_20261225/README.md)

- [一次固定的传感器干预 · PnP-B-261225-008](PnP_Range_Intervention_20261225/protocol.md)　`protocol.md`
- [从冻结输出复算](PnP_Range_Intervention_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[results/means.csv](PnP_Range_Intervention_20261225/results/means.csv) · [results/paired.csv](PnP_Range_Intervention_20261225/results/paired.csv)

### [六条未来轨迹的改进来自哪里？](PnP_Relative_Motion_20261225/README.md)

- [只读几何诊断](PnP_Relative_Motion_20261225/ability_plan.md)　`ability_plan.md`
- [下一步设计之前的几何检验](PnP_Relative_Motion_20261225/alignment_plan.md)　`alignment_plan.md`
- [漏预测能否只靠改变行程挽回？](PnP_Relative_Motion_20261225/bound.md)　`bound.md`
- [相机迁移预案](PnP_Relative_Motion_20261225/camera_protocol.md)　`camera_protocol.md`
- [补充对照 · 用每个采样间隔的位移长度定位](PnP_Relative_Motion_20261225/chord_protocol.md)　`chord_protocol.md`
- [下一步只解决一个问题](PnP_Relative_Motion_20261225/direction.md)　`direction.md`
- [为什么建议先解决地图配准](PnP_Relative_Motion_20261225/input_design.md)　`input_design.md`
- [固定权重后分解输入差异](PnP_Relative_Motion_20261225/inputs_plan.md)　`inputs_plan.md`
- [重新读取验证图像的接线及复算计划](PnP_Relative_Motion_20261225/live_map_plan.md)　`live_map_plan.md`
- [固定权重下的静态地图检验 · PnP-B-261225-011](PnP_Relative_Motion_20261225/map_protocol.md)　`map_protocol.md`
- [给实际检测到的车辆接入静态车道](PnP_Relative_Motion_20261225/map_results.md)　`map_results.md`
- [静态地图的适用边界](PnP_Relative_Motion_20261225/map_stress_plan.md)　`map_stress_plan.md`
- [地图输入的训练对照](PnP_Relative_Motion_20261225/map_training_plan.md)　`map_training_plan.md`
- [什么时候可以把一条车道上的快车和慢车放在一起学习？](PnP_Relative_Motion_20261225/method.md)　`method.md`
- [相机样本与标注样本的对应关系](PnP_Relative_Motion_20261225/overlap_plan.md)　`overlap_plan.md`
- [约束行程的分布和顺序能改善整条预测吗？](PnP_Relative_Motion_20261225/pace_notes.md)　`pace_notes.md`
- [行程分布的独立检验 · PnP-B-261225-010](PnP_Relative_Motion_20261225/pace_protocol.md)　`pace_protocol.md`
- [前缀监督的主要实验](PnP_Relative_Motion_20261225/primary.md)　`primary.md`
- [PnP-B-261225-009 训练前约定](PnP_Relative_Motion_20261225/protocol.md)　`protocol.md`
- [相邻工作和主张界线](PnP_Relative_Motion_20261225/related.md)　`related.md`
- [运行、复算及数据依赖](PnP_Relative_Motion_20261225/reproduce.md)　`reproduce.md`
- [固定训练配置](PnP_Relative_Motion_20261225/training.md)　`training.md`

**汇总表**　[results/maptrain_pairs.csv](PnP_Relative_Motion_20261225/results/maptrain_pairs.csv) · [results/remapped_pairs.csv](PnP_Relative_Motion_20261225/results/remapped_pairs.csv)

### [两秒运动监督能否改善 SparseDrive 的六秒预测？](PnP_Temporal_Training_20261225/README.md)

- [两秒运动变化如何影响原来的六条预测](PnP_Temporal_Training_20261225/method.md)　`method.md`
- [开发试验协议 · PnP-B-261225-007](PnP_Temporal_Training_20261225/protocol.md)　`protocol.md`
- [复算与使用](PnP_Temporal_Training_20261225/reproduce.md)　`reproduce.md`

**汇总表**　[results/by_seed.csv](PnP_Temporal_Training_20261225/results/by_seed.csv) · [results/history_interaction.csv](PnP_Temporal_Training_20261225/results/history_interaction.csv) · [results/means.csv](PnP_Temporal_Training_20261225/results/means.csv)

### [SparseDrive 三小时实测｜下一步该改方向，还是步长？](PnP_Three_Hour_Study_20261225/README.md)

- [方向修正原型](PnP_Three_Hour_Study_20261225/INFERENCE.md)　`INFERENCE.md`
- [逐帧 Bend 推理](PnP_Three_Hour_Study_20261225/deploy/README.md)　`deploy/README.md`
- [13:27，条件排除的最坏情形检查](PnP_Three_Hour_Study_20261225/docs/bounds_plan.md)　`docs/bounds_plan.md`
- [五节点分盒与区间几何判据的复核](PnP_Three_Hour_Study_20261225/docs/box_review.md)　`docs/box_review.md`
- [曲线控制可达性证书独立核查](PnP_Three_Hour_Study_20261225/docs/certificate_audit.md)　`docs/certificate_audit.md`
- [固定联合头的一项输出，另一项还能补救吗？](PnP_Three_Hour_Study_20261225/docs/conditional_audit.md)　`docs/conditional_audit.md`
- [把联合模型的一项输出固定后，另一项还能补救吗](PnP_Three_Hour_Study_20261225/docs/conditional_plan.md)　`docs/conditional_plan.md`
- [步长任意时，方向变化下界的独立核查](PnP_Three_Hour_Study_20261225/docs/cone_audit.md)　`docs/cone_audit.md`
- [给定六条预测，救回一个漏失至少要冒多大代价？](PnP_Three_Hour_Study_20261225/docs/cover.md)　`docs/cover.md`
- [固定最高分轨迹后，五个自由名额能覆盖到什么程度？](PnP_Three_Hour_Study_20261225/docs/cover_audit.md)　`docs/cover_audit.md`
- [两套轨迹压成六条，哪些理论已有先例？](PnP_Three_Hour_Study_20261225/docs/cover_literature.md)　`docs/cover_literature.md`
- [固定六条的保留代价，13:23](PnP_Three_Hour_Study_20261225/docs/cover_plan.md)　`docs/cover_plan.md`
- [原始与修正轨迹并集的离散覆盖对照](PnP_Three_Hour_Study_20261225/docs/discrete_cover.md)　`docs/discrete_cover.md`
- [哪些结论可以从离线求解带到车上？](PnP_Three_Hour_Study_20261225/docs/evidence.md)　`docs/evidence.md`
- [前相机持续失活，最后一次独立扰动检验](PnP_Three_Hour_Study_20261225/docs/front_plan.md)　`docs/front_plan.md`
- [五节点分盒能否支持方向与步长的排除次数排序？](PnP_Three_Hour_Study_20261225/docs/interval_audit.md)　`docs/interval_audit.md`
- [历史分歧和路径长度的混淆](PnP_Three_Hour_Study_20261225/docs/length_control.md)　`docs/length_control.md`
- [正式测评前的锁定决定](PnP_Three_Hour_Study_20261225/docs/locked.md)　`docs/locked.md`
- [同一帧的预测地图置换](PnP_Three_Hour_Study_20261225/docs/map_swap_plan.md)　`docs/map_swap_plan.md`
- [MomAD 全验证流的召回与连续历史](PnP_Three_Hour_Study_20261225/docs/momad_limits.md)　`docs/momad_limits.md`
- [下一项实验只回答一个问题](PnP_Three_Hour_Study_20261225/docs/next.md)　`docs/next.md`
- [移动车辆预测误差来自起点、步长还是方向？](PnP_Three_Hour_Study_20261225/docs/oracle_dev.md)　`docs/oracle_dev.md`
- [速度估计错了，方向的监督还可信吗？](PnP_Three_Hour_Study_20261225/docs/profile.md)　`docs/profile.md`
- [13:16，开发数据上的方向梯度检验](PnP_Three_Hour_Study_20261225/docs/profile_plan.md)　`docs/profile_plan.md`
- [固定六条候选时，怎样检验转向校正的价值？](PnP_Three_Hour_Study_20261225/docs/related_independent.md)　`docs/related_independent.md`
- [从冻结前向分片到逐帧核对](PnP_Three_Hour_Study_20261225/docs/replay_commands.md)　`docs/replay_commands.md`
- [同一辆车在不同地图下，应该转出多不一样的弯？](PnP_Three_Hour_Study_20261225/docs/road_method.md)　`docs/road_method.md`
- [当地图输入不可靠，历史一致性能保住方向修正吗？](PnP_Three_Hour_Study_20261225/docs/road_stress.md)　`docs/road_stress.md`
- [方向分支的事后核查](PnP_Three_Hour_Study_20261225/docs/secondary.md)　`docs/secondary.md`
- [开发过程和判断标准](PnP_Three_Hour_Study_20261225/docs/selection.md)　`docs/selection.md`
- [同一时刻、同一辆车上的方向校正效果](PnP_Three_Hour_Study_20261225/docs/shared_rows.md)　`docs/shared_rows.md`
- [仅开发集的新实验，12:29](PnP_Three_Hour_Study_20261225/docs/teacher_plan.md)　`docs/teacher_plan.md`
- [在线地图的帧间变化会把同一条候选轨迹推偏多远？](PnP_Three_Hour_Study_20261225/docs/temporal_prior_work.md)　`docs/temporal_prior_work.md`
- [一条旧预测要改什么，才可能在六秒里始终跟上同一辆车？](PnP_Three_Hour_Study_20261225/docs/theory.md)　`docs/theory.md`
- [13:36，从真实转向到预测时可用的信号](PnP_Three_Hour_Study_20261225/docs/transfer_plan.md)　`docs/transfer_plan.md`
- [MomAD 外部模型回放预设](PnP_Three_Hour_Study_20261225/external/protocol.md)　`external/protocol.md`
- [冻结算法能否直接迁移到 MomAD？](PnP_Three_Hour_Study_20261225/external/reports/README.md)　`external/reports/README.md`
- [三小时研究决策记录](PnP_Three_Hour_Study_20261225/protocol.md)　`protocol.md`
- [重现与交付边界](PnP_Three_Hour_Study_20261225/reproduce.md)　`reproduce.md`
- [干净验证集上的原生指标分解](PnP_Three_Hour_Study_20261225/results/native_breakdown_clean_val.md)　`results/native_breakdown_clean_val.md`

**图和简报**　[research_brief.pdf](PnP_Three_Hour_Study_20261225/research_brief.pdf)

**汇总表**　[external/reports/paired.csv](PnP_Three_Hour_Study_20261225/external/reports/paired.csv) · [results/clean_val_angular_native.csv](PnP_Three_Hour_Study_20261225/results/clean_val_angular_native.csv) · [results/clean_val_angular_paired.csv](PnP_Three_Hour_Study_20261225/results/clean_val_angular_paired.csv) · [results/clean_val_distribution.csv](PnP_Three_Hour_Study_20261225/results/clean_val_distribution.csv) · [results/clean_val_native.csv](PnP_Three_Hour_Study_20261225/results/clean_val_native.csv)

### [六条未来，什么时候值得留一个名额给定位误差？](PnP_Trajectory_Repair_20261225/README.md)

- [第一轮设计与比较（读出新模型结果前）](PnP_Trajectory_Repair_20261225/design.md)　`design.md`
- [位置偏差怎样进入六条未来轨迹](PnP_Trajectory_Repair_20261225/method.md)　`method.md`
- [接入与复现](PnP_Trajectory_Repair_20261225/reproduce.md)　`reproduce.md`
- [第二轮　先保住原有覆盖，再利用冗余](PnP_Trajectory_Repair_20261225/v2_plan.md)　`v2_plan.md`

**汇总表**　[results/mechanism.csv](PnP_Trajectory_Repair_20261225/results/mechanism.csv) · [results/paired.csv](PnP_Trajectory_Repair_20261225/results/paired.csv)

## 12 月 24 日 · 候选、定位与视觉证据

### [六条行人轨迹的起点分配能学到什么？](PnP_Assignment_Pilot_20261224/decision.md)

- [固定六模式的起点分配试验 · 事前执行协议](PnP_Assignment_Pilot_20261224/protocol.md)　`protocol.md`
- [执行与复算说明](PnP_Assignment_Pilot_20261224/reproduce.md)　`reproduce.md`

**汇总表**　[reports/by_seed.csv](PnP_Assignment_Pilot_20261224/reports/by_seed.csv) · [reports/comparisons.csv](PnP_Assignment_Pilot_20261224/reports/comparisons.csv) · [reports/decomposition.csv](PnP_Assignment_Pilot_20261224/reports/decomposition.csv) · [reports/interaction.csv](PnP_Assignment_Pilot_20261224/reports/interaction.csv) · [reports/interventions.csv](PnP_Assignment_Pilot_20261224/reports/interventions.csv) · [reports/mechanism.csv](PnP_Assignment_Pilot_20261224/reports/mechanism.csv) · [reports/position_calibration.csv](PnP_Assignment_Pilot_20261224/reports/position_calibration.csv) · [reports/strata.csv](PnP_Assignment_Pilot_20261224/reports/strata.csv) · [reports/summary.csv](PnP_Assignment_Pilot_20261224/reports/summary.csv)

### [行人预测选哪一条，改用绝对位置监督有用吗？](PnP_Candidate_Scoring_20261224/README.md)

- [四种准则的配对检验](PnP_Candidate_Scoring_20261224/plan.md)　`plan.md`
- [逐候选估计误差还有哪些创新空间？](PnP_Candidate_Scoring_20261224/prior.md)　`prior.md`
- [冻结评分实验的固定设置](PnP_Candidate_Scoring_20261224/protocol.md)　`protocol.md`
- [复算与审计](PnP_Candidate_Scoring_20261224/reproduce.md)　`reproduce.md`

**汇总表**　[reports/direction.csv](PnP_Candidate_Scoring_20261224/reports/direction.csv) · [reports/gate.csv](PnP_Candidate_Scoring_20261224/reports/gate.csv) · [reports/means.csv](PnP_Candidate_Scoring_20261224/reports/means.csv) · [reports/oracle.csv](PnP_Candidate_Scoring_20261224/reports/oracle.csv) · [reports/split_gain.csv](PnP_Candidate_Scoring_20261224/reports/split_gain.csv)

### [行人已被检出，六条预测为什么仍漏掉未来的方向？](PnP_Direction_Diagnosis_20261224/README.md)


### [最终探索方案　行人的位置不确定性应该分给哪两条未来轨迹？](PnP_Final_Exploration_20261224/README.md)

- [方案依据与复核说明](PnP_Final_Exploration_20261224/audit.md)　`audit.md`
- [只读可行性核对](PnP_Final_Exploration_20261224/scope.md)　`scope.md`

**汇总表**　[ceilings.csv](PnP_Final_Exploration_20261224/ceilings.csv)

### [行人预测改进来自哪里？一次固定输出的研究决策](PnP_Ground_Evidence_20261224/README.md)

- [直接测试是否需要面向预测挑选起点修正幅度](PnP_Ground_Evidence_20261224/adoption_plan.md)　`adoption_plan.md`
- [测距对象与背景的配对检验](PnP_Ground_Evidence_20261224/assignment_plan.md)　`assignment_plan.md`
- [平移是表示起点误差，还是简单增大路径分散？](PnP_Ground_Evidence_20261224/axis_plan.md)　`axis_plan.md`
- [有回波、能穿过和先被遮挡](PnP_Ground_Evidence_20261224/beam_plan.md)　`beam_plan.md`
- [逐人评分和全场景评分为何给出相反判断](PnP_Ground_Evidence_20261224/bridge_plan.md)　`bridge_plan.md`
- [回到纯相机，检验最早的强基线和每条路径的保留价值](PnP_Ground_Evidence_20261224/camera_plan.md)　`camera_plan.md`
- [参照人稳定性与纯相机强基线](PnP_Ground_Evidence_20261224/camera_refit_plan.md)　`camera_refit_plan.md`
- [冻结输出、传感器观测与原生行人评测的复算顺序](PnP_Ground_Evidence_20261224/compute_steps.md)　`compute_steps.md`
- [相邻行人是否正在争用一次测距](PnP_Ground_Evidence_20261224/conflict_plan.md)　`conflict_plan.md`
- [追加的强替代方法](PnP_Ground_Evidence_20261224/control_plan.md)　`control_plan.md`
- [补充实验　允许目标相对速度有误差时，深度证据是否保留？](PnP_Ground_Evidence_20261224/dense_plan.md)　`dense_plan.md`
- [从一个行人出发，逐步排除可能的机制](PnP_Ground_Evidence_20261224/evidence.md)　`evidence.md`
- [等量删点能解释最近回波的收益吗？](PnP_Ground_Evidence_20261224/exact/README.md)　`exact/README.md`
- [等量随机删点的解析对照](PnP_Ground_Evidence_20261224/exact/plan.md)　`exact/plan.md`
- [第二阶段　同一批观测下的低频测距比较](PnP_Ground_Evidence_20261224/fusion_plan.md)　`fusion_plan.md`
- [数量和最高分路径相同，安排给谁是否还重要](PnP_Ground_Evidence_20261224/geometry_control.md)　`geometry_control.md`
- [几何诊断　即便知道框底中心的像素，能判断行人偏近还是偏远吗？](PnP_Ground_Evidence_20261224/ground/README.md)　`ground/README.md`
- [高程误差与双目上限的补充检验](PnP_Ground_Evidence_20261224/ground/extension.md)　`ground/extension.md`
- [真值底中心投影能支持径向纠偏吗？](PnP_Ground_Evidence_20261224/ground/plan.md)　`ground/plan.md`
- [为什么上一帧很难告诉我们这一帧偏近还是偏远？](PnP_Ground_Evidence_20261224/history/README.md)　`history/README.md`
- [旧缓存写入与核查记录](PnP_Ground_Evidence_20261224/history/audit.md)　`history/audit.md`
- [严格过去的尺度迁移](PnP_Ground_Evidence_20261224/history/causal_plan.md)　`history/causal_plan.md`
- [补充迁移稳健性](PnP_Ground_Evidence_20261224/history/drift_plan.md)　`history/drift_plan.md`
- [时序相关与概率标定补充实验](PnP_Ground_Evidence_20261224/history/extension.md)　`history/extension.md`
- [等量历史能解释两批的差异吗？](PnP_Ground_Evidence_20261224/history/matched.md)　`history/matched.md`
- [等量历史下，动态倍率能否改善三秒空间事件预测？](PnP_Ground_Evidence_20261224/history/matched_event.md)　`history/matched_event.md`
- [三秒空间事件的等量历史复核](PnP_Ground_Evidence_20261224/history/matched_event_plan.md)　`history/matched_event_plan.md`
- [等量历史与三秒空间事件的独立复算](PnP_Ground_Evidence_20261224/history/matched_event_reproduce.md)　`history/matched_event_reproduce.md`
- [等量历史复核方案](PnP_Ground_Evidence_20261224/history/matched_plan.md)　`history/matched_plan.md`
- [时序证据实验计划](PnP_Ground_Evidence_20261224/history/plan.md)　`history/plan.md`
- [历史时序复核说明](PnP_Ground_Evidence_20261224/history/reproduce.md)　`history/reproduce.md`
- [补充问题　仅用其他无标注录制能否移植尺度？](PnP_Ground_Evidence_20261224/history/transfer_plan.md)　`history/transfer_plan.md`
- [晚期反转是因为起点歧义消失，还是运动误差没有展开](PnP_Ground_Evidence_20261224/horizon_plan.md)　`horizon_plan.md`
- [在完全相同的误差边缘分布下检验位置与运动是否需要联合表示](PnP_Ground_Evidence_20261224/joint_protocol.md)　`joint_protocol.md`
- [延迟测距验证](PnP_Ground_Evidence_20261224/lag_plan.md)　`lag_plan.md`
- [最后一个反证：在相同校准后，是否还必须按目标的质量和方向分配位置误差](PnP_Ground_Evidence_20261224/matched_spread_plan.md)　`matched_spread_plan.md`
- [SparseDrive 原生行人 EPA 核对口径](PnP_Ground_Evidence_20261224/native_notes.md)　`native_notes.md`
- [恢复项目的 EPA，并拆开中心和轨迹各自的影响](PnP_Ground_Evidence_20261224/native_plan.md)　`native_plan.md`
- [同样的逐时刻概率，跨时刻相关性有独立价值吗](PnP_Ground_Evidence_20261224/path_field_plan.md)　`path_field_plan.md`
- [定位质量能否直接当作预测时的存在权重](PnP_Ground_Evidence_20261224/presence_plan.md)　`presence_plan.md`
- [门内有点，却没有一个属于行人时，该如何预测？](PnP_Ground_Evidence_20261224/prior/association.md)　`prior/association.md`
- [站在审稿人一边看本轮结果](PnP_Ground_Evidence_20261224/prior/decision.md)　`prior/decision.md`
- [定位偏差能否由观测辨认，怎样影响行人预测？](PnP_Ground_Evidence_20261224/prior/geometry.md)　`prior/geometry.md`
- [一束激光穿过候选行人位置，能否替检测纠偏？](PnP_Ground_Evidence_20261224/prior/rays.md)　`prior/rays.md`
- [一次历史测距能支持多久的行人预测？](PnP_Ground_Evidence_20261224/prior/temporal.md)　`prior/temporal.md`
- [同样的六条未来，为什么换一个分数就能改变结论？](PnP_Ground_Evidence_20261224/probability.md)　`probability.md`
- [真实观测能否判断行人被检测得偏近还是偏远？](PnP_Ground_Evidence_20261224/protocol.md)　`protocol.md`
- [对概率校准基本不敏感的反证](PnP_Ground_Evidence_20261224/rank_plan.md)　`rank_plan.md`
- [记录最终等面积反证对标定样本的依赖](PnP_Ground_Evidence_20261224/rank_sensitivity_plan.md)　`rank_sensitivity_plan.md`
- [射线附近的实测回波](PnP_Ground_Evidence_20261224/ray_plan.md)　`ray_plan.md`
- [改变参照库重新计算，而非仅对既有预测抽样](PnP_Ground_Evidence_20261224/refit_plan.md)　`refit_plan.md`
- [当前检测重配对　哪些行人会被错误回波拉走？](PnP_Ground_Evidence_20261224/rematch/README.md)　`rematch/README.md`
- [检测层重配对](PnP_Ground_Evidence_20261224/rematch/plan.md)　`rematch/plan.md`
- [回波归属审计](PnP_Ground_Evidence_20261224/rematch/truth_notes.md)　`rematch/truth_notes.md`
- [怎么复查这些结果](PnP_Ground_Evidence_20261224/reproduce.md)　`reproduce.md`
- [强对照：方向正确，还是多铺一些面积即可](PnP_Ground_Evidence_20261224/rotate_plan.md)　`rotate_plan.md`
- [把整帧行人放在同一张图上评分](PnP_Ground_Evidence_20261224/scene_plan.md)　`scene_plan.md`
- [误差分布的形状能否改变结论](PnP_Ground_Evidence_20261224/shape_plan.md)　`shape_plan.md`
- [如果量程判断有错，有必要保留部分原位置吗](PnP_Ground_Evidence_20261224/six_plan.md)　`six_plan.md`
- [第三批核对前确定比较对象](PnP_Ground_Evidence_20261224/third_plan.md)　`third_plan.md`
- [纯相机证据的首轮比较](PnP_Ground_Evidence_20261224/visual_plan.md)　`visual_plan.md`
- [同一段未来内分离位置与时序](PnP_Ground_Evidence_20261224/window_plan.md)　`window_plan.md`

**汇总表**　[exact/reports/summary.csv](PnP_Ground_Evidence_20261224/exact/reports/summary.csv) · [ground/reports/coverage.csv](PnP_Ground_Evidence_20261224/ground/reports/coverage.csv) · [ground/reports/overlap.csv](PnP_Ground_Evidence_20261224/ground/reports/overlap.csv) · [history/reports/causal.csv](PnP_Ground_Evidence_20261224/history/reports/causal.csv) · [history/reports/causal_paired.csv](PnP_Ground_Evidence_20261224/history/reports/causal_paired.csv) · [history/reports/decomposition.csv](PnP_Ground_Evidence_20261224/history/reports/decomposition.csv) · [history/reports/paired.csv](PnP_Ground_Evidence_20261224/history/reports/paired.csv) · [history/reports/robustness.csv](PnP_Ground_Evidence_20261224/history/reports/robustness.csv) · [history/reports/subgroups.csv](PnP_Ground_Evidence_20261224/history/reports/subgroups.csv) · [history/reports/summary.csv](PnP_Ground_Evidence_20261224/history/reports/summary.csv) · [rematch/reports/attribution.csv](PnP_Ground_Evidence_20261224/rematch/reports/attribution.csv) · [rematch/reports/intervals.csv](PnP_Ground_Evidence_20261224/rematch/reports/intervals.csv) · [rematch/reports/summary.csv](PnP_Ground_Evidence_20261224/rematch/reports/summary.csv) · [reports/joint_scores.csv](PnP_Ground_Evidence_20261224/reports/joint_scores.csv) · [reports/third_joint_scores.csv](PnP_Ground_Evidence_20261224/reports/third_joint_scores.csv)

### [行人的位置估偏了，六条未来为什么会一起偏？](PnP_Horizon_Evidence_20261224/README.md)

- [把定位误差带入行人轨迹预测](PnP_Horizon_Evidence_20261224/method.md)　`method.md`
- [论文边界与后续实验](PnP_Horizon_Evidence_20261224/prior.md)　`prior.md`
- [复算协议与数据索引](PnP_Horizon_Evidence_20261224/reproduce.md)　`reproduce.md`

**汇总表**　[reports/area.csv](PnP_Horizon_Evidence_20261224/reports/area.csv) · [reports/groups.csv](PnP_Horizon_Evidence_20261224/reports/groups.csv) · [reports/intervention.csv](PnP_Horizon_Evidence_20261224/reports/intervention.csv) · [reports/support.csv](PnP_Horizon_Evidence_20261224/reports/support.csv)

### [已检出行人的起点误差，应该传给六条未来轨迹多少？](PnP_Literature_20261224/README.md)

- [作者版(https://arxiv.org/pdf/2405.19620) §3.2–3.4、图2/4、附录 A、B.2–4，细节与源码核对(c](PnP_Literature_20261224/batches/core.md)　`batches/core.md`
- [以下数值限于原表内对照。A 包括实际使用传感器图像的预测器，即使轨迹历史是否来自在线跟踪尚不清楚。C 以评测、干预、数据研究为主要贡献。文中“未](PnP_Literature_20261224/batches/errors.md)　`batches/errors.md`
- [本批只用公开文献。先查 arXiv、CVF、ECVA 原文，再用作者主页、IEEE/ACM 条目、出版社 DOI、会议议程、DBLP 与高校机构](PnP_Literature_20261224/batches/errors_log.md)　`batches/errors_log.md`
- [本节比较均在各文自身协议内。未列的预训练、匹配细则、采样间隔或硬件预算没有充分核实，不能默认与本地一致。表内小数照录各文量纲。以下“未回答”针对](PnP_Literature_20261224/batches/recent.md)　`batches/recent.md`
- [- 第一批按英文题名、作者组与会议检索 DMAD、MASAR、ForeSight、DualAD、PARA-Drive、Li‑ViP3D++、De](PnP_Literature_20261224/batches/recent_log.md)　`batches/recent_log.md`
- [以下六篇均属于 B。实验值来自论文，复核指比对原表、公式和文字说明。除另注外均为给定轨迹 ID 的边缘预测，无在线检测匹配或原生 EPA。真实未](PnP_Literature_20261224/batches/trajectory.md)　`batches/trajectory.md`
- [2026-12-24，第一批核对 NeurIPS Proceedings、CVF、arXiv、PMLR、IEEE Xplore 和补充材料。已记](PnP_Literature_20261224/batches/trajectory_log.md)　`batches/trajectory_log.md`
- [复核实际网络、评价函数和公开实现](PnP_Literature_20261224/code.md)　`code.md`
- [逐篇回读与反例](PnP_Literature_20261224/deep_reading.md)　`deep_reading.md`
- [逐目标配对复算和可证伪边界](PnP_Literature_20261224/evidence.md)　`evidence.md`
- [第一批原文后的初判 · 2026-12-24 11:19 CST](PnP_Literature_20261224/initial.md)　`initial.md`
- [唯一值得先验证的问题和实验设计](PnP_Literature_20261224/method.md)　`method.md`
- [检索与复核日志](PnP_Literature_20261224/search_log.md)　`search_log.md`

**图和简报**　[method.svg](PnP_Literature_20261224/method.svg)

**汇总表**　[novelty_matrix.csv](PnP_Literature_20261224/novelty_matrix.csv) · [papers.csv](PnP_Literature_20261224/papers.csv) · [preprints.csv](PnP_Literature_20261224/preprints.csv)

### [行人位置偏了 25 厘米，运动头会多预测多少位移？](PnP_Position_Response_20261224/README.md)

- [复算协议](PnP_Position_Response_20261224/reproduce.md)　`reproduce.md`
- [历史位置一起挪动，第一层时序注意力有什么变化？](PnP_Position_Response_20261224/temporal.md)　`temporal.md`

**汇总表**　[reports/decomposition.csv](PnP_Position_Response_20261224/reports/decomposition.csv) · [reports/fidelity.csv](PnP_Position_Response_20261224/reports/fidelity.csv) · [reports/metrics.csv](PnP_Position_Response_20261224/reports/metrics.csv) · [reports/response.csv](PnP_Position_Response_20261224/reports/response.csv) · [reports/stability.csv](PnP_Position_Response_20261224/reports/stability.csv)

### [同一名行人，六条未来必须共用一个起点吗？](PnP_Radial_Probe_20261224/README.md)

- [从共同平移到不同起点，判断在哪一步改变](PnP_Radial_Probe_20261224/evidence.md)　`evidence.md`
- [追加的探索边界](PnP_Radial_Probe_20261224/followup_plan.md)　`followup_plan.md`
- [幅值与候选选择的可辨识性](PnP_Radial_Probe_20261224/magnitude_plan.md)　`magnitude_plan.md`
- [论文方法提案　哪些未来路径应该使用不同的起点](PnP_Radial_Probe_20261224/method.md)　`method.md`
- [多起点假设的只读诊断](PnP_Radial_Probe_20261224/origin_plan.md)　`origin_plan.md`
- [最接近的先例与最严格的拒稿理由](PnP_Radial_Probe_20261224/prior_art.md)　`prior_art.md`
- [最高分轨迹保护的补充检查](PnP_Radial_Probe_20261224/protect_plan.md)　`protect_plan.md`
- [冻结感知缓存的行人径向位置探针](PnP_Radial_Probe_20261224/protocol.md)　`protocol.md`
- [强基线的最后反证与停止规则](PnP_Radial_Probe_20261224/rank_plan.md)　`rank_plan.md`
- [数据边界、指标和复核方式](PnP_Radial_Probe_20261224/reproduction.md)　`reproduction.md`

**图和简报**　[evidence.svg](PnP_Radial_Probe_20261224/evidence.svg) · [method.svg](PnP_Radial_Probe_20261224/method.svg)

**汇总表**　[reports/decomposition.csv](PnP_Radial_Probe_20261224/reports/decomposition.csv) · [reports/metrics.csv](PnP_Radial_Probe_20261224/reports/metrics.csv) · [reports/rank_contrast.csv](PnP_Radial_Probe_20261224/reports/rank_contrast.csv) · [reports/rank_groups.csv](PnP_Radial_Probe_20261224/reports/rank_groups.csv) · [reports/rank_risks.csv](PnP_Radial_Probe_20261224/reports/rank_risks.csv)

### [两个人走到同一个路口，六条预测为什么只覆盖一种走法？](PnP_Turn_Replay_20261224/README.md)

- [回放与复算](PnP_Turn_Replay_20261224/reproduce.md)　`reproduce.md`
- [行人运动方向在什么时候进入候选集？](PnP_Turn_Replay_20261224/temporal.md)　`temporal.md`

**汇总表**　[reports/comparisons.csv](PnP_Turn_Replay_20261224/reports/comparisons.csv) · [reports/population.csv](PnP_Turn_Replay_20261224/reports/population.csv)

## 早期基线、研究审查与诊断

### [动态车辆六模式覆盖的归因复核](archive/Mode_Coverage_D/README.md)


### [D 组固定六模式终点诊断](archive/PnP_Endpoint_D/README.md)

- [SparseDrive 动态车辆的终点修正诊断](archive/PnP_Endpoint_D/plan.md)　`plan.md`

### [动态车辆全程漏失复核与六模式覆盖诊断](archive/d0_geometry_kit/README.md)


### [EB-PnP v1 实验记录](archive/eb_pnp_v1/README.md)

- [EB-PnP v1 架构](archive/eb_pnp_v1/architecture.md)　`architecture.md`
- [EB-PnP v1 工程验收](archive/eb_pnp_v1/implementation_report.md)　`implementation_report.md`
- [已知局限](archive/eb_pnp_v1/known_limitations.md)　`known_limitations.md`
- [EB-PnP v1 的研究假设与相关工作](archive/eb_pnp_v1/novelty_boundary.md)　`novelty_boundary.md`
- [训练与评测协议](archive/eb_pnp_v1/training_protocol.md)　`training_protocol.md`

### [EB-PnP V2](archive/eb_pnp_v2/README.md)

- [EB-PnP V2 与 ORBU](archive/eb_pnp_v2/architecture.md)　`architecture.md`
- [工程验证记录](archive/eb_pnp_v2/implementation_report.md)　`implementation_report.md`
- [解释边界](archive/eb_pnp_v2/known_limitations.md)　`known_limitations.md`
- [EB-PnP V2 独立训练 seed 对照](archive/eb_pnp_v2/seed_comparison.md)　`seed_comparison.md`
- [S1 长训对照协议](archive/eb_pnp_v2/training_protocol.md)　`training_protocol.md`
- [固定 V1 起点与失效分析](archive/eb_pnp_v2/v1_failure_analysis.md)　`v1_failure_analysis.md`

### [EB-PnP V3：反事实任务效用反馈](archive/eb_pnp_v3/README.md)

- [检测反馈与 CTUF](archive/eb_pnp_v3/architecture.md)　`architecture.md`
- [解释范围](archive/eb_pnp_v3/known_limitations.md)　`known_limitations.md`
- [两个训练 seed 的 S1 评分](archive/eb_pnp_v3/seed_comparison.md)　`seed_comparison.md`
- [局部任务效用](archive/eb_pnp_v3/task_utility_definition.md)　`task_utility_definition.md`
- [V3 预先固定的 S1 协议](archive/eb_pnp_v3/training_protocol.md)　`training_protocol.md`

### [FACS 冻结候选身份与有效输出预算审计 V1](archive/facs_identity_audit_v1/README.md)

- [判据与唯一建议](archive/facs_identity_audit_v1/decision.md)　`decision.md`
- [身份支撑审计预注册](archive/facs_identity_audit_v1/protocol.md)　`protocol.md`
- [复算、验收与字段](archive/facs_identity_audit_v1/reproduction.md)　`reproduction.md`

### [FACS-PnP V1.1 ｜ 固定名额下的运动候选选择](archive/facs_pnp_v1_1/README.md)

- [判定 ｜ 显式未来关系证据不足](archive/facs_pnp_v1_1/decision.md)　`decision.md`
- [模型及信息边界](archive/facs_pnp_v1_1/architecture.md)　`architecture.md`
- [FACS-PnP V1.1 预注册](archive/facs_pnp_v1_1/protocol.md)　`protocol.md`
- [直接相关工作核查](archive/facs_pnp_v1_1/related_work.md)　`related_work.md`
- [运行、核验与恢复](archive/facs_pnp_v1_1/reproduction.md)　`reproduction.md`

### [运动预测引导的弱检测候选复查 V1](archive/forecast_guided_detection_v1/README.md)

- [复查结构、梯度与候选追踪](archive/forecast_guided_detection_v1/architecture.md)　`architecture.md`
- [运动预测引导的弱检测候选复查 V1 预注册](archive/forecast_guided_detection_v1/protocol.md)　`protocol.md`
- [配置与复核](archive/forecast_guided_detection_v1/reproduction.md)　`reproduction.md`

### [GDC-PnP V1 · 几何分量监督能否优于普通轨迹残差学习？](archive/gdc_pnp_v1/README.md)

- [几何解耦式感知与预测耦合](archive/gdc_pnp_v1/architecture.md)　`architecture.md`
- [证据边界与复查方法](archive/gdc_pnp_v1/known_limitations.md)　`known_limitations.md`
- [两个种子的直接比较](archive/gdc_pnp_v1/seed_comparison.md)　`seed_comparison.md`
- [原生系统指标与成对差值](archive/gdc_pnp_v1/system_comparison.md)　`system_comparison.md`
- [GDC-PnP V1 固定协议](archive/gdc_pnp_v1/training_protocol.md)　`training_protocol.md`

### [OME-PnP V1 · 真实历史检测位置能否改善未来轨迹预测？](archive/ome_pnp_v1/README.md)

- [OME-PnP V1 结构](archive/ome_pnp_v1/architecture.md)　`architecture.md`
- [解释边界和本地复查](archive/ome_pnp_v1/known_limitations.md)　`known_limitations.md`
- [同流直接比较](archive/ome_pnp_v1/seed_comparison.md)　`seed_comparison.md`
- [OME-PnP V1 固定开发协议](archive/ome_pnp_v1/training_protocol.md)　`training_protocol.md`

### [OMSIA-V1 · 感知运动状态信息增量与未来轨迹预测潜力分析](archive/oracle_motion_state_v1/README.md)

- [统一诊断探针](archive/oracle_motion_state_v1/architecture.md)　`architecture.md`
- [时间因果性](archive/oracle_motion_state_v1/causality_audit.md)　`causality_audit.md`
- [结论与边界](archive/oracle_motion_state_v1/conclusion.md)　`conclusion.md`
- [从图像到评分](archive/oracle_motion_state_v1/data_flow.md)　`data_flow.md`
- [原生 EPA 究竟损失在哪里](archive/oracle_motion_state_v1/epa_bottleneck_decomposition.md)　`epa_bottleneck_decomposition.md`
- [从真实历史到冻结替换](archive/oracle_motion_state_v1/history_information_analysis.md)　`history_information_analysis.md`
- [状态定义与可用性](archive/oracle_motion_state_v1/oracle_definition.md)　`oracle_definition.md`
- [OMSIA-V1 预注册](archive/oracle_motion_state_v1/protocol.md)　`protocol.md`
- [复核与重放](archive/oracle_motion_state_v1/reproduction.md)　`reproduction.md`
- [唯一优先方向 E · 运动预测辅助的检测覆盖与持续感知](archive/oracle_motion_state_v1/research_decision.md)　`research_decision.md`
- [全量数值索引](archive/oracle_motion_state_v1/tables.md)　`tables.md`
- [训练、恢复与完整性](archive/oracle_motion_state_v1/training_summary.md)　`training_summary.md`

### [D_dev 上的检测特征与运动梯度诊断](archive/pnp_a_feasibility_v1/README.md)

- [本地决策](archive/pnp_a_feasibility_v1/decision.md)　`decision.md`
- [A0 的可微后缀与唯一切边](archive/pnp_a_feasibility_v1/graph.md)　`graph.md`
- [复算与断点](archive/pnp_a_feasibility_v1/reproduce.md)　`reproduce.md`

### [B 路线唯一配对补证 V1](archive/pnp_b_one_check_v1/README.md)

- [INSUFFICIENT_COMMON_SUPPORT](archive/pnp_b_one_check_v1/decision.md)　`decision.md`
- [B 配对补证 V1 · 结果前锁定](archive/pnp_b_one_check_v1/protocol.md)　`protocol.md`

### [PnP B 路线两个问题 · 开发集 V1](archive/pnp_b_two_questions_v1/README.md)

- [Q1_ORDER_PROTECTION · Q2_GAIN_NOT_ESTABLISHED](archive/pnp_b_two_questions_v1/decision.md)　`decision.md`
- [两个科学问题 V1 事先锁定](archive/pnp_b_two_questions_v1/protocol.md)　`protocol.md`
- [本地复核](archive/pnp_b_two_questions_v1/reproduce.md)　`reproduce.md`

### [C0 · 固定单主体预测的双主体配对核查](archive/pnp_c0_pairing/README.md)

- [C0 决策 · HEADROOM_ONLY](archive/pnp_c0_pairing/decision.md)　`decision.md`
- [C0 本地事先锁定](archive/pnp_c0_pairing/protocol.md)　`protocol.md`
- [本地复算](archive/pnp_c0_pairing/reproduce.md)　`reproduce.md`

### [C1 · 真实在线历史与固定双主体配对](archive/pnp_c1_history/README.md)

- [C1 决策 · GAIN_NOT_ESTABLISHED](archive/pnp_c1_history/decision.md)　`decision.md`
- [C1 本地锁定](archive/pnp_c1_history/protocol.md)　`protocol.md`

### [博士课题最后一个研究点 · PnP 方向复审](archive/pnp_direction_review_v1/README.md)

- [HOLD_FOR_ONE_CHECK · SparseDrive_role = OBSERVATION_SOURCE](archive/pnp_direction_review_v1/decision.md)　`decision.md`
- [草案，未预注册，未执行](archive/pnp_direction_review_v1/one_check.md)　`one_check.md`
- [只读复核](archive/pnp_direction_review_v1/reproduce.md)　`reproduce.md`
- [事后探索性复审 · 2026-12-18](archive/pnp_direction_review_v1/review_scope.md)　`review_scope.md`

### [D0 冻结轨迹几何复核](archive/pnp_dynamic_motion_d0_review/README.md)


### [动态车辆与六模式轨迹覆盖先导 V1](archive/pnp_dynamic_motion_v1/README.md)

- [HISTORY_INCREMENT_BELOW_TARGET](archive/pnp_dynamic_motion_v1/decision.md)　`decision.md`
- [计算图、监督与冻结](archive/pnp_dynamic_motion_v1/architecture.md)　`architecture.md`
- [分片和统计字典](archive/pnp_dynamic_motion_v1/cache_schema.md)　`cache_schema.md`
- [本机复现](archive/pnp_dynamic_motion_v1/reproduction.md)　`reproduction.md`

### [Expanded Stage-2 Baseline Training v1](archive/pnp_expanded_training_v1/README.md)

- [Expanded Stage-2 Baseline Training v1](archive/pnp_expanded_training_v1/training_protocol.md)　`training_protocol.md`

### [冻结轨迹修正的完整官方验证集评估](archive/pnp_full_validation_v1/README.md)

- [Frozen Prediction Refinement · Full Validation Assessment v1](archive/pnp_full_validation_v1/protocol.md)　`protocol.md`
- [从感知反馈到冻结轨迹修正](archive/pnp_full_validation_v1/research_summary.md)　`research_summary.md`

### [SparseDrive-S 对象内当前与未来联合细化](archive/pnp_joint_refinement_v1/README.md)

- [对象内部的当前与未来联合细化](archive/pnp_joint_refinement_v1/architecture.md)　`architecture.md`
- [结果的适用范围](archive/pnp_joint_refinement_v1/known_limitations.md)　`known_limitations.md`
- [S1 两个训练 seed 的原生结果](archive/pnp_joint_refinement_v1/seed_comparison.md)　`seed_comparison.md`
- [固定训练与判定协议](archive/pnp_joint_refinement_v1/training_protocol.md)　`training_protocol.md`

### [弱观测实例记忆写入审计 V1](archive/pnp_memory_write_audit_v1/README.md)

- [INSUFFICIENT_IDENTIFIABLE_SUPPORT](archive/pnp_memory_write_audit_v1/decision.md)　`decision.md`
- [检测写入与诊断边界](archive/pnp_memory_write_audit_v1/architecture.md)　`architecture.md`
- [复现与字段](archive/pnp_memory_write_audit_v1/reproduction.md)　`reproduction.md`

### [D 动态车辆六模式覆盖归因](archive/pnp_mode_coverage_d/README.md)


### [行人状态重放 P0](archive/pnp_ped_state_p0/README.md)

- [P0 决策 · REPLAY_NOT_ESTABLISHED](archive/pnp_ped_state_p0/decision.md)　`decision.md`
- [仅复算 P0](archive/pnp_ped_state_p0/reproduce.md)　`reproduce.md`

### [PnP 平台评估 · MomAD 开环对照](archive/pnp_platform_transition_v1/README.md)

- [七种架构中的感知状态与运动损失](archive/pnp_platform_transition_v1/architecture_comparison.md)　`architecture_comparison.md`
- [MomAD 3 秒规划版实测记录](archive/pnp_platform_transition_v1/momad_reproduction.md)　`momad_reproduction.md`
- [唯一候选方案：在检测解码中学习视觉对应与未来运动模式的联合分布](archive/pnp_platform_transition_v1/proposed_method.md)　`proposed_method.md`
- [研究缺口](archive/pnp_platform_transition_v1/research_gap.md)　`research_gap.md`

### [RAHQ-PnP V1 · 行人运动查询朝向校正](archive/pnp_rahq_v1/README.md)

- [RESPONSE_GAIN_NOT_ESTABLISHED](archive/pnp_rahq_v1/decision.md)　`decision.md`
- [真实后缀与梯度边界](archive/pnp_rahq_v1/architecture.md)　`architecture.md`
- [主机复算与恢复](archive/pnp_rahq_v1/reproduce.md)　`reproduce.md`

### [H1 独立录制验证 v1](archive/pnp_recording_holdout_v1/README.md)

- [H1 独立录制验证 v1 预注册协议](archive/pnp_recording_holdout_v1/protocol.md)　`protocol.md`

### [PnP 官方起点与共同目标诊断 v1](archive/pnp_result_diagnosis_v1/README.md)


### [场景条件化的运动预测与覆盖保护](archive/pnp_scene_coverage_v1/README.md)

- [场景条件化的运动预测与覆盖保护](archive/pnp_scene_coverage_v1/decision.md)　`decision.md`
- [冻结边界与场景接口](archive/pnp_scene_coverage_v1/architecture.md)　`architecture.md`
- [本地数据字典](archive/pnp_scene_coverage_v1/cache_schema.md)　`cache_schema.md`
- [执行对照](archive/pnp_scene_coverage_v1/deviations.md)　`deviations.md`
- [本轮在 D0 停止。只训练逻辑 seed 0（2035），5 折 × 4 个头，各 420 步，共 8,400 次更新、403,200 个训练帧](archive/pnp_scene_coverage_v1/interpretation.md)　`interpretation.md`
- [数学与计量约定](archive/pnp_scene_coverage_v1/math.md)　`math.md`
- [本机执行与核验](archive/pnp_scene_coverage_v1/reproduction.md)　`reproduction.md`

### [同帧感知假设与第三方预测 · D_dev V1](archive/pnp_scene_hypotheses_v1/README.md)

- [决策记录](archive/pnp_scene_hypotheses_v1/decision.md)　`decision.md`
- [只读影子路径](archive/pnp_scene_hypotheses_v1/architecture.md)　`architecture.md`
- [实验协议摘录](archive/pnp_scene_hypotheses_v1/protocol.md)　`protocol.md`
- [报告复核](archive/pnp_scene_hypotheses_v1/reproduce.md)　`reproduce.md`

### [PnP 场景隔离与 BN 运行统计诊断 v1](archive/pnp_state_protocol_v1/README.md)

- [S1 冻结参数评测协议](archive/pnp_state_protocol_v1/protocol.md)　`protocol.md`

### [UPM-PnP V1 · 面向感知不确定性传播的多模态运动预测](archive/upm_pnp_v1/README.md)

- [网络结构与对照](archive/upm_pnp_v1/architecture.md)　`architecture.md`
- [判定与科研边界](archive/upm_pnp_v1/conclusion.md)　`conclusion.md`
- [历史预测的 EPA 逐项复算](archive/upm_pnp_v1/epa_failure_decomposition.md)　`epa_failure_decomposition.md`
- [实现核查](archive/upm_pnp_v1/implementation.md)　`implementation.md`
- [状态分布与传播](archive/upm_pnp_v1/mathematical_formulation.md)　`mathematical_formulation.md`
- [UPM-PnP V1 预注册](archive/upm_pnp_v1/protocol.md)　`protocol.md`
- [直接重合核查](archive/upm_pnp_v1/related_work.md)　`related_work.md`
- [复核与恢复](archive/upm_pnp_v1/reproduction.md)　`reproduction.md`
- [可证伪问题](archive/upm_pnp_v1/research_hypothesis.md)　`research_hypothesis.md`
- [训练与资源账本](archive/upm_pnp_v1/training_summary.md)　`training_summary.md`

### [VCM-PnP V1 · 视觉对应与未来运动模式联合建模](archive/vcm_pnp_v1/README.md)

- [视觉对应与未来模式联合建模](archive/vcm_pnp_v1/architecture.md)　`architecture.md`
- [解释边界与工程记录](archive/vcm_pnp_v1/known_limitations.md)　`known_limitations.md`
- [联合软分配与条件采样](archive/vcm_pnp_v1/mathematical_formulation.md)　`mathematical_formulation.md`
- [逐种子结果](archive/vcm_pnp_v1/seed_comparison.md)　`seed_comparison.md`
- [VCM-PnP V1 正式训练预注册](archive/vcm_pnp_v1/training_protocol.md)　`training_protocol.md`

### [VEQ-PnP V1 · 行人运动查询校正](archive/veq_pnp_v1/README.md)

- [网络接口及复核](archive/veq_pnp_v1/method.md)　`method.md`
- [VEQ-PnP V1 固定协议](archive/veq_pnp_v1/protocol.md)　`protocol.md`

