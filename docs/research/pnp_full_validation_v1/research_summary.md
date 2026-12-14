# 从感知反馈到冻结轨迹修正

## 工程证据

[EB-PnP V1](../eb_pnp_v1/README.md) 通过了梯度、缓存、未来标注隔离、恢复与短训练检查。统一 grid_sample 后端的等价性和早期生产 CUDA 差异分别保留。[场景隔离实验](../pnp_state_protocol_v1/README.md) 确立了逐场景清空状态的对照路径，恢复官方 BN 不能在两次训练中一致修复退化。[T2](../pnp_expanded_training_v1/README.md) 从官方 Stage 1 初始化，在 100 个训练场景、49 个录制、4,034 帧上完成双 seed 预算，训练范围仍限于子集。[MomAD](../pnp_platform_transition_v1/README.md) 验证了外部模型在现有硬件上的运行可行性。上述证据各自只覆盖实际执行的条件。

## 性能证据与机制边界

- [EB V2](../eb_pnp_v2/README.md) 在缺证据加 6 m 错历史时两次抑制了错误反馈，也减少了正确历史利用。开发集任务增益没有稳定复现。[V3](../eb_pnp_v3/README.md) 局部效用方向准确率 37.19% 和 40.14%，均低于多数类。效用假设未成立。
- [Joint Refinement](../pnp_joint_refinement_v1/README.md) 双向相对单向的 EPA_macro 差为 +0.00329 和 −0.00616。[H1](../pnp_recording_holdout_v1/README.md) 上 A_384 相对官方起点为 −0.03841 和 −0.02420。有限覆盖下的适配风险有实测依据，具体原因未被单独确定。
- [GDC](../gdc_pnp_v1/README.md) 中 R 与 G 使用相同容量，R 只受绝对轨迹监督。H1 的 G−R 平均 −0.001829，显式几何分解监督的额外价值未成立。[OME](../ome_pnp_v1/README.md) 在 H1 将恒速历史换为真实历史，O−C 为 0 和 −0.000180，未支持历史观测增益。
- [VCM](../vcm_pnp_v1/README.md) 确实形成非独立视觉与运动分配，但 H1 的 J−I 为 +0.004812 和 −0.000563。消除依赖的反事实流两次略高，保留 VISUAL_MOTION_COUPLING_NOT_ESTABLISHED。

## 普通残差与原创性

本轮只检验 GDC 实验中保留的两份普通残差权重。共享 A0 的检测状态、置信度、跟踪与地图限定了可归因的变化范围。即使末端修正改善预测，也无法据此推断感知状态学到了更多未来信息，或联合网络具备论文所需的新颖性。S1 与 H1 已参与开发决策，扩大至完整 val 仍只有两个此前未用的录制。所有历史判定保持原样。

完整 S2 的 [实测结果](README.md) 给出了更具体的性能边界。R0 和 R1 在共同目标上均降低了两类 minADE、minFDE，原生 EPA_macro 增量为 +0.002595 和 +0.002495。平均 +0.002545 低于 +0.003，车辆 MR 略升，规划变化方向不一致。保留距离误差改善的证据，正式判定 FROZEN_REFINEMENT_BENEFIT_NOT_ESTABLISHED_ON_FULL_VAL。本轮在此停止。
