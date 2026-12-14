# 直接重合核查

核查范围是论文摘要、公开正文或补充材料及题录。未逐项复现外部实现，也无法据检索证明首创。

- [Ivanovic 等，ICRA 2022](https://research.nvidia.com/publication/2022-05_propagating-state-uncertainty-through-trajectory-forecasting) 已明确研究感知状态不确定性向轨迹分布的传播和校准，最直接限制本研究的原创性主张。[Zhang 等，TPAMI 2023](https://pubmed.ncbi.nlm.nih.gov/37159310/) 研究检测跟踪噪声对预测的影响。[不完美跟踪下的不确定性感知预测](https://arxiv.org/abs/2608.30899) 进一步说明仅有概率输出与真实跟踪输入不足以构成新贡献。
- [MASAR](https://arxiv.org/abs/2602.13003) 借外观校正过去运动。[ICRA 2026 收录](https://scholar4ai.com/proceedings/icra/2026) 以二级题录交叉核对。[ForeSight](https://openaccess.thecvf.com/content/ICCV2025/papers/Papais_ForeSight_Multi-View_Streaming_Joint_Object_Detection_and_Trajectory_Forecasting_ICCV_2025_paper.pdf) 以双向学习和共享查询记忆连接检测与预测。[SHARP](https://arxiv.org/abs/2603.28091) 研究短窗流式预测。UPM 冻结记忆与检测，仅在读出后利用当前实例和时间有效性，无法验证双向表征学习。
- [ViP3D](https://openaccess.thecvf.com/content/CVPR2023/papers/Gu_ViP3D_End-to-End_Visual_Trajectory_Prediction_via_3D_Agent_Queries_CVPR_2023_paper.pdf) 已用三维查询连接视觉与预测。[FutureDet](https://openaccess.thecvf.com/content/CVPR2022/papers/Peri_Forecasting_From_LiDAR_via_Future_Object_Detection_CVPR_2022_paper.pdf) 以未来检测产生多未来。本实验固定视觉骨干和模式数，不能归因到感知改善。
- [Hallgarten 第三章](https://hsbiblio.uni-tuebingen.de/xmlui/bitstream/handle/10900/163858/Dissertation_Hallgarten.pdf?isAllowed=y&sequence=1#page=60) 已讨论 sigma 点与多模态轨迹重建。[MultiPath++](https://arxiv.org/abs/2111.14973) 研究预测聚合，[轨迹聚类与合成](https://openaccess.thecvf.com/content/ICCV2021/papers/Sun_Three_Steps_to_Multimodal_Trajectory_Prediction_Modality_Clustering_Classification_and_ICCV_2021_paper.pdf) 也覆盖模式提炼。

可检验的增量限于当前四维误差后验与行为模式的条件响应、零扰动可退化的质量分配，以及以相同预算剥离常数扩张和逐实例对应的实验。高斯、三角分解、求积点、无迹变换、NLL、注意力与聚类均属已有技术。未核实是否已有完全相同的组合，不能用组件拼接或单次正向差值主张首创。
