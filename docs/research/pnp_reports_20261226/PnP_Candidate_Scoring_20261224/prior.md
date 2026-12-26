# 逐候选估计误差还有哪些创新空间？

[回到研究决策](README.md)　2026-12-24　定向查新

**最直接的反例是 TPCN。** 把“预测一条轨迹的误差，按低误差选轨”写成创新点，很难通过已有工作的检验。把输出换成 ADE，或者增加短时评分，也分别面临相近工作。本轮能回答的是在同一真实检测输入下，单独改变起点约定和时间范围有无净收益。

Wenchao Sun 等，*SparseDrive: End-to-End Autonomous Driving via Sparse Scene Representation*，[论文](https://arxiv.org/abs/2405.19620)及[作者代码](https://github.com/swc-17/SparseDrive)。本轮重新读取作者仓库，代码链接对应主分支，括号内为核对时的 Git blob 短哈希。

1. [nuScenes 转换第 342–362 行](https://github.com/swc-17/SparseDrive/blob/main/tools/data_converter/nuscenes_converter.py#L342-L362)（f7d346d299）将第一步减去标注框中心，之后取相邻位移，并构造有效步掩码。
2. [get_cls_target 第 8–21 行](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/target.py#L8-L21)（521044f7df）对预测和目标分别累积，按掩码乘欧氏距离，沿时间取平均，再选距离最小的模式。代码没有为这一步加上当前检测中心误差。
3. [小模型第二阶段配置](https://github.com/swc-17/SparseDrive/blob/main/projects/configs/sparsedrive_small_stage2.py#L59-L62)（94cd08567b）给运动 12 步、六个模式，给自车 6 步。[select 函数](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/decoder.py#L153-L183)（fa673cfa1d）取最大类别 sigmoid。[rescore 第 190–260 行](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/decoder.py#L190-L260) 默认保留一个高分运动模式，将前六步累积后加上检测中心，过滤检测置信度小于 0.5 的框。该过程只在启用重评分时发生。

这三处差异允许直接拆分监督口径。推理缓存重建的索引不能代表联合训练时每次匹配的实际指派。规划器还使用朝向、长宽和自车候选，行人中心 ADE 不能替代碰撞判断。

| 文献与版本 | 原文依据 | 能否否定本轮贡献 |
|---|---|---|
| Maosheng Ye 等，*TPCN: Temporal Point Cloud Networks for Motion Forecasting*，[CVPR 2021](https://doi.org/10.1109/CVPR46437.2021.01116) | [式 2–5](https://arxiv.org/pdf/2103.03067#page=5) 用 Smooth L1 回归每条候选终点误差，推理按估计误差升序排列。[表 4](https://arxiv.org/pdf/2103.03067#page=8) 在 Argoverse 验证集由分类换为误差回归，minADE₁ 从 1.44 到 1.34，minFDE₁ 从 3.14 到 2.95，MR₁ 从 0.54 到 0.50。 | 直接覆盖误差回归选路。本文重做同容量 FDE 对照，未复现其整网。原论文没有在此表隔离相机检测起点。 |
| Hang Zhao 等，*TNT: Target-driven Trajectory Prediction*，[CoRL 2020，PMLR 2021](https://proceedings.mlr.press/v155/zhao21b.html) | [§4.4，式 5–6](https://proceedings.mlr.press/v155/zhao21b/zhao21b.pdf#page=5) 用整条轨迹各时刻平方距离的最大值生成温度软标签，交叉熵训练评分并去重。 | 从完整误差生成软评分已有先例。它还要在大量候选中保证多样性。 |
| Younwoo Choi 等，*DICE: Diverse Diffusion Model with Scoring for Trajectory Prediction*，[IEEE IV 2024](https://doi.org/10.1109/IV55156.2024.10588780)，正文核读 2023 作者稿 | [式 12–13](https://arxiv.org/pdf/2310.14570#page=4) 将 ADE 与加权 FDE 用于评分监督，使用交叉熵。[表 II–III](https://arxiv.org/pdf/2310.14570#page=6) 结合扩散采样与筛选。 | 轨迹平均误差参与评分不新。采样与筛选共同变化，不能据表给冻结六条后的独立收益。 |
| Sergio Casas 等，*DeTra: A Unified Model for Object Detection and Trajectory Forecasting*，ECCV 2024 | [第 9 页 Forecasting refinement loss](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/12207.pdf#page=9) 对匹配检测，以未来中心最接近真值的模式为胜者，用交叉熵监督概率和负对数似然监督胜者路径。 | 真实检测与未来中心选优已有先例。联合细化的结果没有单独给出两种起点约定的作用。 |
| Sandro Papais 等，*ForeSight: Multi-View Streaming Joint Object Detection and Trajectory Forecasting*，ICCV 2025 | [作者稿 §3.2–3.3](https://arxiv.org/pdf/2508.07089#page=5) 对检测与预测联合训练，使用 ADE、FDE 和最近模式分类。 | 已涉及实际感知输入与多种预测损失。该段不足以确定最近模式计算是否纳入当前检测偏差。 |
| Markus Knoche 等，*Towards Metric-Agnostic Trajectory Forecasting*，[ECCV 2026 录用名单](https://eccv.ecva.net/Conferences/2026/AcceptedPapers) | [§4、§5.2、附录 D](https://arxiv.org/html/2607.01133v1) 分别计算 3、5、8 秒端点置信度，按同名次拼接，整条提交使用 8 秒端点置信度。 | 按时长评分已有先例。其目标含 Waymo mAP，拼接后可能改变候选。本轮严格保留六条原路径。 |

- Diyi Liu 等，*RankFormer: A Propose-then-Select Transformer for Multi-Agent Multimodal Trajectory Prediction*，[2026 年 v4](https://arxiv.org/abs/2604.07126v4)。[式 21–24、32–34](https://arxiv.org/pdf/2604.07126v4#page=6) 将模式与上下文特征结合，用停止梯度的归一化 ADE 生成温度软标签。该设计直接质疑用 ADE 训练选路的新颖性。本轮实际比较了硬分类、ADE 回归和 FDE 回归，未复现其软标签训练。
- *PAMR: Precedence-Aware Mode Repair for Multimodal Trajectory Forecasting*，[2026 年 v1，补充材料 S3、表 S2](https://arxiv.org/html/2612.09020v1)。针对成对冲突候选，作者单列同容量直接重排序对照。可借鉴其排除增加模型容量的设计，本轮没有检验多智能体先后关系。

沿用前序台账的 138 项筛查、116 项正文核读、38 项精读，直接感知输入类正文 51 项、精读 22 项。此次聚焦逐候选代价、起点约定与时长，单列九项文献或源码证据，含前序重查。未将它们加进累计数量。

- 以 `motion forecasting displacement regression trajectory confidence`、`trajectory scoring ADE FDE ranking soft targets`、`horizon-specific endpoint confidence`、`joint object detection trajectory forecasting closest mode` 等组合检索，并沿 TPCN、TNT、DICE、RankFormer 等题名追查。
- 对照 IEEE、PMLR、ECCV 录用表、DBLP、arXiv 原文及 GitHub 作者仓库。按题名、作者与 DOI 归并版本。DICE 归入 IEEE IV 正式记录。未能稳定访问的 CVF 正文以对应作者稿核对。预印本只按已查版本陈述。
- 在 GitHub 以 TPCN、DICE、RankFormer 题名和任务词检索，未据此确定相应完整官方实现。没有把检索未命中解读为无代码或无其他先例。资料足以质疑回归选路、用 ADE 打分与时长评分三项宽泛主张，本次停止扩充目录。
- 实际科研决策依赖本地固定候选的对照。不同数据集、候选数和输出指标不作横向排名。没有检索证据能保证本轮具体组合首创。
