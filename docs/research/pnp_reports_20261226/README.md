# SparseDrive 联合感知与运动预测

**研究问题**　检测和跟踪出现误差时，哪些误差会传给未来六秒的轨迹，哪些能够被新观测纠正？

[有向道路四组实验](PnP_Scene_Network_20261226/directional/README.md)　·　[五折对照](PnP_Scene_Network_20261226/crossfit/README.md)　·　[研究决策与停止条件](PnP_Scene_Network_20261226/crossfit/decision_rules.md)　·　[按问题阅读 12 项判断](GUIDE.md)　·　[全部报告和附表](CONTENTS.md)

**12 月 27 日，四组道路实验已完成。** 在完全相同的采样位置与方向辅助监督下，有向道路组的宏 EPA 和完整窗宏 minFDE 均落后于只读道路强度的对照。与原生相比，有向组的完整窗宏 minFDE 增加 1.11 厘米，直接读取该表征的移动汽车增加 10.52 厘米。交换相反方向后，12.29% 的首选模式改变，预测精度没有稳定下降。相同网络对方向信号的响应和这一信号的实际预测收益应分开报告。

**研究决定**　结束当前冻结主干、追加道路读出器的结构路线。单步先验干预对原生相对 minADE 的平均影响未能排除零，不能据此宣称降低误差传播。全部结果为开发验证，复用了此前的 150 场。新增[配对表与传播检验](PnP_Scene_Network_20261226/directional/README.md)、[结构图](PnP_Scene_Network_20261226/directional/road_design.pdf)和[单页结果](PnP_Scene_Network_20261226/directional/road_effects.pdf)。

![有向道路实验与配对差值](PnP_Scene_Network_20261226/directional/road_effects.png)

[五折训练暴露对照](PnP_Scene_Network_20261226/crossfit/README.md)中，同一批目标在 Stage 2 未参与该场景训练的模型上，六秒 minADE 增加 5.90 厘米。固定原生运动头时，换用折外感知和地图的差值仍有 5.30 和 3.44 厘米。改用折外观测训练下游预测器，主试验没有稳定收益。[五折配对图](PnP_Scene_Network_20261226/crossfit/paired_effects.pdf) · [固定运动头结果](PnP_Scene_Network_20261226/crossfit/results/sensitivity/head_cross.csv)

## 建议的阅读顺序

| 要核对的问题 | 对应报告 |
|---|---|
| 训练预算是否公平，改变训练观测有何效果 | [此前的追加训练](PnP_Scene_Network_20261226/motion_evidence/README.md) · [五折设计](PnP_Scene_Network_20261226/crossfit/protocol.md) · [监督配对](PnP_Scene_Network_20261226/crossfit/downstream.md) |
| 定位误差、速度误差与预测如何关联 | [历史外推干预](PnP_Scene_Network_20261226/propagation/README.md) · [定位与速度交叉干预](PnP_Scene_Network_20261226/motion_evidence/identification.md) · [两项误差分解](PnP_Scene_Network_20261226/crossfit/decomposition.md) |
| 如何核查网络架构和车人交互 | [联合网络](PnP_Scene_Network_20261226/README.md) · [道路表征](PnP_Scene_Network_20261226/representation/README.md) · [运动和异构交互](PnP_Scene_Network_20261226/motion_evidence/design.md) |
| 文献与创新边界有哪些直接证据 | [文献复核](PnP_Literature_20261224/README.md) · [论文表](PnP_Literature_20261224/papers.csv) · [逐项对照](PnP_Literature_20261224/novelty_matrix.csv) |

## 按阶段阅读

### 12 月 26 至 27 日 · 场景网络与误差传播

- [相同图像信息下，显式道路方向能否减少轨迹预测误差？](PnP_Scene_Network_20261226/directional/README.md)
- [训练时见过的场景，会让运动预测低估感知误差吗？](PnP_Scene_Network_20261226/crossfit/README.md)
- [感知误差如何传给轨迹预测，先解决训练和评价的可比性](PnP_Scene_Network_20261226/motion_evidence/README.md)
- [目标定位更准，为什么运动反而估错了？](PnP_Scene_Network_20261226/propagation/README.md)
- [给周车预测建立共享的有向道路表征](PnP_Scene_Network_20261226/representation/README.md)
- [新观测能帮助选路线，能否也帮助生成更准的路线？](PnP_Scene_Network_20261226/campaign/README.md)
- [用同一份视觉证据更新目标、身份和多种未来](PnP_Scene_Network_20261226/README.md)　

### 12 月 25 日 · 运动、几何与训练

- [什么时候该纠正取图方向？](PnP_Alignment_Decision_20261225/README.md)　
- [能否在预测当下区分方向错误和步长错误？](PnP_Conditional_Information_20261225/README.md)　
- [起点估近时，后半段位移也容易估短吗？](PnP_Independence_20261225/README.md)　
- [有限的六条轨迹，该给定位误差留几个名额？](PnP_Joint_Origin_Motion_20261225/README.md)　
- [检测和跟踪稳定后，六条轨迹为什么仍然全漏？](PnP_Motion_Audit_20261225/README.md)　
- [当前定位更准，六秒预测能否稳定少漏？](PnP_Range_Intervention_20261225/README.md)　
- [六条未来轨迹的改进来自哪里？](PnP_Relative_Motion_20261225/README.md)　
- [两秒运动监督能否改善 SparseDrive 的六秒预测？](PnP_Temporal_Training_20261225/README.md)　
- [SparseDrive 三小时实测｜下一步该改方向，还是步长？](PnP_Three_Hour_Study_20261225/README.md)　
- [六条未来，什么时候值得留一个名额给定位误差？](PnP_Trajectory_Repair_20261225/README.md)　

### 12 月 24 日 · 文献、行人与候选轨迹

- [六条行人轨迹的起点分配能学到什么？](PnP_Assignment_Pilot_20261224/decision.md)　
- [行人预测选哪一条，改用绝对位置监督有用吗？](PnP_Candidate_Scoring_20261224/README.md)　
- [行人已被检出，六条预测为什么仍漏掉未来的方向？](PnP_Direction_Diagnosis_20261224/README.md)　
- [最终探索方案　行人的位置不确定性应该分给哪两条未来轨迹？](PnP_Final_Exploration_20261224/README.md)　
- [行人预测改进来自哪里？一次固定输出的研究决策](PnP_Ground_Evidence_20261224/README.md)　
- [行人的位置估偏了，六条未来为什么会一起偏？](PnP_Horizon_Evidence_20261224/README.md)　
- [已检出行人的起点误差，应该传给六条未来轨迹多少？](PnP_Literature_20261224/README.md)　
- [行人位置偏了 25 厘米，运动头会多预测多少位移？](PnP_Position_Response_20261224/README.md)　
- [同一名行人，六条未来必须共用一个起点吗？](PnP_Radial_Probe_20261224/README.md)　
- [两个人走到同一个路口，六条预测为什么只覆盖一种走法？](PnP_Turn_Replay_20261224/README.md)　

### 早期基线与诊断

- [动态车辆六模式覆盖的归因复核](archive/Mode_Coverage_D/README.md)　
- [D 组固定六模式终点诊断](archive/PnP_Endpoint_D/README.md)　
- [动态车辆全程漏失复核与六模式覆盖诊断](archive/d0_geometry_kit/README.md)　
- [EB-PnP v1 实验记录](archive/eb_pnp_v1/README.md)　
- [EB-PnP V2](archive/eb_pnp_v2/README.md)　
- [EB-PnP V3：反事实任务效用反馈](archive/eb_pnp_v3/README.md)　
- [FACS 冻结候选身份与有效输出预算审计 V1](archive/facs_identity_audit_v1/README.md)　[decision.md](archive/facs_identity_audit_v1/decision.md)
- [FACS-PnP V1.1 ｜ 固定名额下的运动候选选择](archive/facs_pnp_v1_1/README.md)　[decision.md](archive/facs_pnp_v1_1/decision.md)
- [运动预测引导的弱检测候选复查 V1](archive/forecast_guided_detection_v1/README.md)　
- [GDC-PnP V1 · 几何分量监督能否优于普通轨迹残差学习？](archive/gdc_pnp_v1/README.md)　
- [OME-PnP V1 · 真实历史检测位置能否改善未来轨迹预测？](archive/ome_pnp_v1/README.md)　
- [OMSIA-V1 · 感知运动状态信息增量与未来轨迹预测潜力分析](archive/oracle_motion_state_v1/README.md)　[conclusion.md](archive/oracle_motion_state_v1/conclusion.md) · [research_decision.md](archive/oracle_motion_state_v1/research_decision.md)
- [D_dev 上的检测特征与运动梯度诊断](archive/pnp_a_feasibility_v1/README.md)　[decision.md](archive/pnp_a_feasibility_v1/decision.md)
- [B 路线唯一配对补证 V1](archive/pnp_b_one_check_v1/README.md)　[decision.md](archive/pnp_b_one_check_v1/decision.md)
- [PnP B 路线两个问题 · 开发集 V1](archive/pnp_b_two_questions_v1/README.md)　[decision.md](archive/pnp_b_two_questions_v1/decision.md)
- [C0 · 固定单主体预测的双主体配对核查](archive/pnp_c0_pairing/README.md)　[decision.md](archive/pnp_c0_pairing/decision.md)
- [C1 · 真实在线历史与固定双主体配对](archive/pnp_c1_history/README.md)　[decision.md](archive/pnp_c1_history/decision.md)
- [博士课题最后一个研究点 · PnP 方向复审](archive/pnp_direction_review_v1/README.md)　[decision.md](archive/pnp_direction_review_v1/decision.md)
- [D0 冻结轨迹几何复核](archive/pnp_dynamic_motion_d0_review/README.md)　
- [动态车辆与六模式轨迹覆盖先导 V1](archive/pnp_dynamic_motion_v1/README.md)　[decision.md](archive/pnp_dynamic_motion_v1/decision.md)
- [Expanded Stage-2 Baseline Training v1](archive/pnp_expanded_training_v1/README.md)　
- [冻结轨迹修正的完整官方验证集评估](archive/pnp_full_validation_v1/README.md)　
- [SparseDrive-S 对象内当前与未来联合细化](archive/pnp_joint_refinement_v1/README.md)　
- [弱观测实例记忆写入审计 V1](archive/pnp_memory_write_audit_v1/README.md)　[decision.md](archive/pnp_memory_write_audit_v1/decision.md)
- [D 动态车辆六模式覆盖归因](archive/pnp_mode_coverage_d/README.md)　
- [行人状态重放 P0](archive/pnp_ped_state_p0/README.md)　[decision.md](archive/pnp_ped_state_p0/decision.md)
- [PnP 平台评估 · MomAD 开环对照](archive/pnp_platform_transition_v1/README.md)　
- [RAHQ-PnP V1 · 行人运动查询朝向校正](archive/pnp_rahq_v1/README.md)　[decision.md](archive/pnp_rahq_v1/decision.md)
- [H1 独立录制验证 v1](archive/pnp_recording_holdout_v1/README.md)　
- [PnP 官方起点与共同目标诊断 v1](archive/pnp_result_diagnosis_v1/README.md)　
- [场景条件化的运动预测与覆盖保护](archive/pnp_scene_coverage_v1/README.md)　[decision.md](archive/pnp_scene_coverage_v1/decision.md)
- [同帧感知假设与第三方预测 · D_dev V1](archive/pnp_scene_hypotheses_v1/README.md)　[decision.md](archive/pnp_scene_hypotheses_v1/decision.md)
- [PnP 场景隔离与 BN 运行统计诊断 v1](archive/pnp_state_protocol_v1/README.md)　
- [UPM-PnP V1 · 面向感知不确定性传播的多模态运动预测](archive/upm_pnp_v1/README.md)　[conclusion.md](archive/upm_pnp_v1/conclusion.md)
- [VCM-PnP V1 · 视觉对应与未来运动模式联合建模](archive/vcm_pnp_v1/README.md)　
- [VEQ-PnP V1 · 行人运动查询校正](archive/veq_pnp_v1/README.md)　

## 阅读范围

本版汇集 408 份报告、研究约定和说明文档，以及 126 张汇总表、11 份 PDF。按课题合并来自不同工作目录的同版材料。历史方案保留当时的判断，后续判断见日期较晚的报告。

这是公开阅读版。逐帧回放、个体案例、样本和录制标识、运行日志、机器信息、数据缓存及模型权重已排除。含实测坐标的图不在公开版中。仅供本地复核的脚本、附件名称可能作为普通文字出现。实验数据口径随阶段变化，跨报告比较请先核对原始类别、匹配范围、预测时长和训练预算。
