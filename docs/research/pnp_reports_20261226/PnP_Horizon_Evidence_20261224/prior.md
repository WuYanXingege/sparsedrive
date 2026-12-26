# 论文边界与后续实验

**本轮能成立的是一个有真实输入支持的问题和一套经验证的简单解法。** 已经有人严格写出过共享初始偏差的联合概率公式。直接把四档查表当作全部的论文创新，说服力有限。值得研究的部分是，定位误差怎样通过联合感知与预测系统进入绝对运动分布，怎样把这部分影响与未来行为分歧分开检验。

核查时间为 2026 年 12 月 24 日。前期总表 `../PnP_Literature/papers.csv` 包含 138 项去重候选，其中 116 项查过正文，38 项精读。直接研究感知输入的 A 类有 51 项查正文、22 项精读，包含较宽的任务范围。以下补查未重复计数。本轮按 detection uncertainty propagation、Gaussian trajectory、initial position error、calibration、time-correlated collision probability、joint occupancy 等检索原文和作者实现。专用学术 MCP 未挂载，本次用网页与全文检索、arXiv、作者仓库、GitHub 文件接口及固定本地源码核对。下面按直接相关性列代表作。作者稿与正式版本按同一项处理。

| 已核原文和位置 | 已经做到的事 | 对本课题的约束 |
|---|---|---|
| [On the Evaluation of Collision Probability Along a Path，IEEE Transactions on Robotics 2024](https://doi.org/10.1109/TRO.2024.3463479) · [作者稿 H3、Lemma 3、式 25–26](https://arxiv.org/pdf/2311.08204#page=5) | 整条确定路径只承受一次初始位置偏差，对所有时刻碰撞域的并集积分。 | 与当前共享平移的数学形式直接重合。六模式加权和离散卷积都是常规实现。 |
| [Fast and Accurate Collision Probability Estimation for Autonomous Vehicles using Adaptive Sigma-Point Sampling，2025 作者稿，式 2–6](https://arxiv.org/pdf/2507.06149#page=3) | 用同一标准随机向量经各时刻不同的矩阵映射，近似时序相关，并研究整段概率积分。 | 把固定偏差换成随时间变化的比例已有先例。与 Monte Carlo 的数值一致性和对真实事件的预测准确性是两项检验。 |
| [Propagating State Uncertainty Through Trajectory Forecasting，ICRA 2022，式 2、表 IV](https://arxiv.org/pdf/2110.03267#page=6) | 将跟踪协方差和分布距离引入预测。在 nuScenes 的 CenterPoint 与 AB3DMOT 车辆实验中，三秒 NLL 从 0.61 变为 0.57。 | 传播状态协方差已有直接感知输入证据。原始指标、主体类别和输入不同，不能横向排名。 |
| [MultiPath: Multiple Probabilistic Anchor Trajectory Hypotheses for Behavior Prediction，式 2](https://arxiv.org/pdf/1910.05449#page=3) | 给定锚点后，各时刻的分布按条件独立分解。 | 本轮独立对照先锁定一条运动路径，再按各步未进入概率相乘，避免把逐步换行为混入对照。 |
| [MTP-GO，式 21b](https://arxiv.org/pdf/2302.00735#page=7) · [作者代码 base_mdn.py](https://github.com/westny/mtp-go/blob/d42769a10602d5cce043a043c2629efb2c1f3905/base_mdn.py#L28-L94) | 扩展卡尔曼滤波传播状态与过程协方差，代码以很小的固定初始不确定性起步。 | 位置加位移模型只要把初始位置协方差换成感知测量值，便可产生相同的共享平移项。应保留为强基线。 |
| [Uncertainty-Aware Trajectory Forecasting from Imperfect Tracking，2026 作者稿 §3](https://arxiv.org/pdf/2608.30899#page=5) · [UNCV Workshop 日程](https://uncertainty-cv.github.io/2026/program/) | 用全协方差结合定位和关联歧义，学习逐步高斯输出，使用干净轨迹教师。 | 定位质量和关联不确定性需要分开。给每帧增加高斯头不能自动决定跨步相关。 |
| [Control-Ready Uncertainty for Trajectory Diffusion，2026 年 10 月预印本 §3 与附录 C](https://arxiv.org/html/2610.12431v1) | 以带状与低秩精度结构表示扩散模型的轨迹不确定性，提取逐步协方差并用于控制代价。 | 跨步相关结构已有复杂实现。需要追踪误差来自哪里，并与单步边缘相同的对照比较。 |

- [Sparse4D v3 式 3](https://arxiv.org/pdf/2311.11722#page=5)给出中心质量目标。SparseDrive 的 [SparseBox3DLoss](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/detection3d/losses.py#L74-L80) 用三维中心距离 d 的 exp(−d) 监督。预测值不是已知的二维定位方差，也不能按 −log(q) 唯一还原真实偏差。本轮只用 q 将其他录制的实际平面残差分档。
- [检测解码](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/detection3d/decoder.py#L65-L101)中，最终检测分为原类别分乘中心质量，随后排序。导出的 cls_scores 保留旧顺序。本次对本地提交 d77c26d 同样核对。若直接逐行相除，开发集和历史流分别会有 2,047 和 3,384 次被分到错误的质量档。这个问题只影响如此恢复质量的读法，不能把原始轨迹误差归因于它。核对表
- [运动监督](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/target.py#L8-L33)用相对累积位移选模式。随后[运动解码器](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/decoder.py#L79-L90)对每个模式的增量求和，加同一个预测框中心。模型有机会通过内部特征间接吸收位置误差，但共同的末端平移是确定的数据通路。
- [规划解码器](https://github.com/swc-17/SparseDrive/blob/main/projects/mmdet3d_plugin/models/motion/decoder.py#L188-L285)重评分默认只取最高分运动路径，使用前三秒。本实验的区域概率图是额外的预测输出，未接入原规划。重新分配分数、旋转轨迹、扩展行为模式均不是本方案的必要步骤。

以行人正从路缘走向斑马线为例。当前中心估远，上一帧位置也可能估远。若两帧偏差接近，位移仍可能较准。若只有这一帧估远，速度和实例特征可能把这次偏差继续传给未来位移。单纯扩大每帧的预测范围无法区分两种过程。

**拟检验的量是同一次定位扰动对未来绝对位置的响应。** 对保持对应的第 k 条路径，在第 t 步写成 yₖₜ = p + dₖₜ。把检测状态中的二维位置扰动 δ 变换到原坐标系，未来变化的一阶表达为 δ + Jₖₜ δ，J 表示运动头相对位移对单个目标定位扰动的局部导数。现有解法相当于仅保留第一项。全场景坐标旋转不会替代这个干预。

1. 先只动解码后的 p 作为已知响应的正对照，检查六条路径在所有时刻是否精确移动 δ。随后固定图像、检测匹配、类别和模式，分别扰动当前查询的位置输入、当前和历史位置输入。重算受影响的框编码与运动交互，记录哪些输入保持原样。需要额外头部回放，当前缓存无法单独证明上游效应。
2. 对同一实例做正负成对的小幅径向和等幅切向扰动。共同起点项可解析扣除，剩余项测量运动分支的响应。用相同观测的多档扰动检查局部线性，模式身份不稳定时另外报告集合距离。不要把对人为扰动的响应直接当成对自然定位残差的无偏估计。
3. 有稳定的响应后，才考虑从实例查询、框编码和已有历史中估计每个时间点的二维响应矩阵，监督来源是上一步的扰动差。保留六个运动分支，先停止该监督向检测头反传，避免靠改变检测结果或分数来改写样本。若每步响应不同，不能再把整段直接做同一个卷积，应在同一次起点随机变量上联合求积。
4. 优先比较当前四档标定、距离与质量联合十六档、固定时间放大、常速度协方差传播、等容量直接概率回归和对应关系打乱。主指标仍为固定区域事件的积分 Brier，同时保留逐时误差、给定面积的覆盖、原生检测与运动指标。若简单时间放大已能复现效果，或仅在人工扰动上改善，就没有采用复杂网络的证据。

这是下一轮方法设计，本轮已实测的是四档标定与共享平移。现有结果支持用作低成本模型，也给新网络提供了需要超过的实测基线。
