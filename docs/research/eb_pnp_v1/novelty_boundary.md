# EB-PnP v1 的研究假设与相关工作

本轮核查聚焦五项与 SparseDrive 时间反馈最接近的工作。研究假设是，在已有联合感知和预测网络内，将当前目标存在性、历史身份归属和该历史的运动可信度分开估计，并允许当前观测拒绝身份历史及其运动建议。更新后的多模态对象状态在同一时间步供检测和预测消费。需要通过受控实验检验这种处理能否抑制错误反馈、改善校准，并保留遮挡下仍有效的历史信息。

## 已确认的机制

| 工作及证据范围 | 与 EB-PnP 的实质重合 | 本轮拟验证的差异 |
| --- | --- | --- |
| ForeSight，ICCV 2025，全文 §3.2–3.3 | 保留过去预测的多种未来假设，将时间对齐的历史预测供流式检测和预测使用，作者以 tracking-free 的方式实现并共享任务记忆。 | 对新观测显式估计历史身份、无匹配概率和条件运动可靠性，测量低可信历史对检测与下一轮预测的共同影响。 [作者全文](https://arxiv.org/html/2508.07089v1) |
| BridgeAD，CVPR 2025，全文 §3.2–3.4、§9.2 | 保存多步 motion/planning queries，以时间对齐的历史 motion queries 通过交叉注意力改进检测，附录还讨论 query 对 beliefs 的编码。 | 在相同历史输入下比较特征反馈和显式无匹配／拒绝历史的概率更新，逐项衡量身份错配与运动冲突。 [作者全文](https://arxiv.org/html/2503.14182v1) |
| MASAR，ICRA 2026，全文 §III-C–D | 生成多种向后运动候选，从历史特征中采样外观证据并加权聚合，再选定轨迹模式、更新历史轨迹并条件化未来预测。外观和运动候选的相互作用已有直接先例。 | 以旧预测为先验，在当前观测下保留或拒绝历史假设的质量，进一步检验身份错配和运动失配能否由不同变量识别。 [作者全文](https://arxiv.org/html/2602.13003v1) |
| MAD，CVPR 2025，全文 §3 | 采用时间对齐的轨迹记忆形成检测建议，组合检测和记忆 proposals 进行细化与打分，并可恢复遮挡目标。论文训练时固定已有检测器。 | 在共同训练的 SparseDrive 中更新已有对象 queries，直接比较遮挡下的有效历史与当前观测冲突时的拒绝行为。 [CVF 全文](https://openaccess.thecvf.com/content/CVPR2025/papers/Agro_MAD_Memory-Augmented_Detection_of_3D_Objects_CVPR_2025_paper.pdf) · [作者项目](https://waabi.ai/research/mad) |
| UC-Track，IEEE T-ITS 2026，仅书目信息与摘要 | 摘要描述置信度驱动的不确定 queries、基于历史信息的不确定性感知细化，以及将预测位置用作下一帧检测的参考点。 | 已知重合覆盖不确定性、任务耦合和运动反馈。对身份关联、拒绝状态与校准细节暂保留判断，待取得全文核查。 [论文 DOI](https://doi.org/10.1109/TITS.2026.3687222) · [TRID 摘要](https://trid.trb.org/View/2780922) |

其他直接先例包括 PF-Track 用过去与预测未来支持 3D 跟踪，AffiniPred 将软身份相似度注入多模态预测，MTP 以多个跟踪假设减少跟踪误差传播，以及显式将感知状态不确定性传播到预测、改善校准的研究。上述机制都应计入已有工作，研究主张限于当前 SparseDrive 实现中这组变量、更新规则与验证证据的组合。[PF-Track，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Pang_Standing_Between_Past_and_Future_Spatio-Temporal_Modeling_for_Multi-Camera_3D_CVPR_2023_paper.pdf) · [AffiniPred，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Weng_Whose_Track_Is_It_Anyway_Improving_Robustness_to_Tracking_Errors_CVPR_2022_paper.pdf) · [MTP，IV 2022](https://arxiv.org/abs/2110.09481) · [状态不确定性传播，ICRA 2022](https://research.nvidia.com/publication/2022-05_propagating-state-uncertainty-through-trajectory-forecasting)

## 支撑主张所需的实验证据

- 在同一划分、权重来源、随机种子、训练步数和输出接口上，比较 SparseDrive、仅历史特征反馈、加入身份关联、加入运动可靠性的增量版本，以及参数量和计算量匹配的非概率融合对照。
- 单独测量缺历史、历史身份错配、有正确身份但运动冲突、历史有效而当前证据弱四种条件。分别记录拒绝质量、关联误差、检测、跟踪、预测与校准，结合独立干预判断究竟是什么机制在抑制错误反馈。
- 追踪检测与预测消费的状态以及跨帧写回，验证两者使用同一版本的更新结果。记录对规划的影响时保留该任务的原始评测条件，并将机制分析使用的开发集指标明确标记。

当前证据支持选题边界和上述可证伪假设。工程验收、开发集诊断和完整验证集比较分别记录。UC-Track 全文尚未取得，这项核查的结论以摘要披露的机制为限。
