# 站在审稿人一边看本轮结果

补查至北京时间 2026 年 12 月 25 日。主文献库和此前的方法核查沿用同一项目的 `PnP_Literature`。库中 138 项去重贡献，核过正文 116 项，其中精读 38 项。A 类真实感知到其他主体预测有 51 项正文、22 项精读，进一步限道路场景核心为 36 项。B 类 54/12，C 类 11/4。正文关联 28 个期刊贡献族，部分只读了作者早稿或前身。此次对反例的回查与专题补查和该库有重叠，不把条数相加。原始五个文件仍在同级目录，压缩包内附该轮已归档的资料包，主库的早期建议应与本轮实测结论区分。

“给每个框一个存在概率，再给它一个位置分布，用运动轨迹的并集回答区域查询，现有方法都能做到。你新增的那一步，在相同概率校准、相同空间预算下改进了什么？”

| 拟议贡献 | 可核验的直接依据 | 判断与应做的对照 |
|---|---|---|
| 把存在和位置分开，并据此算区域里有没有人 | Kängsepp 与 Kull，[Calibrating Perception Uncertainty for Autonomous Driving](https://doi.org/10.1142/S0218488526500212)，[第 12 页](https://arxiv.org/pdf/2211.04340#page=12)已给出漏检项、各目标存在概率与条件重叠概率合成公式。[第 14 页](https://arxiv.org/pdf/2211.04340#page=14)把位置分成距离、方向两个正交分量，分别校准，并校准存在与像素级占据。[第 17 页](https://arxiv.org/pdf/2211.04340#page=17)报告 FIERY 的行人存在 ECE，未经校准 0.185，逐像素校准 0.109，逐对象校准 0.016。 | **已有直接先例。** 这是存在校准实验，不能拿来和本轮三秒 Brier 数值排名。本轮把未检目标额外概率设为零，仍要承担无输出目标带来的损失。该文在原库为 E25，2022 年早版与 2026 年期刊版同计一次。 |
| 跨时刻只取一次初始位置误差 | [On the Evaluation of Collision Probability Along a Path，T-RO 2024，H3、引理 3、式 25–26](https://arxiv.org/pdf/2311.08204#page=5)把一个固定随机变量对整条路径的影响变成对碰撞域并集积分。 | **数学操作相同。** 机器人路径、行人中心、离散圆盘的任务不同。将其套在六条预测上不足以形成网络贡献。要在相同逐时刻概率下只改变偏移的时间关系。 |
| 存在概率与类别和位置条件密度分离 | [Object Detection as Probabilistic Set Prediction，ECCV 2022，式 2–3、图 2](https://research.chalmers.se/publication/533928/file/533928_Fulltext.pdf#page=5) 给出 Bernoulli 目标与空集、单体密度的分解。[Detecting Darting Out Pedestrians With Occlusion Aware Sensor Fusion of Radar and Stereo Camera，T-IV，式 5–10](https://pure.tudelft.nl/ws/portalfiles/portal/149825096/Detecting_Darting_Out_Pedestrians_With_Occlusion_Aware_Sensor_Fusion_of_Radar_and_Stereo_Camera.pdf#page=6) 区分进入、留存和条件运动。 | **已有先例。** 2 m 内配对成功、确有其人、将持续被看见、未来会到达某区域是四个不同事件。任何一个频率都不能自动替代另三个。 |
| 用当前占据和多模态运动组成未来场景 | [MP3，CVPR 2021，§3.2](https://openaccess.thecvf.com/content/CVPR2021/papers/Casas_MP3_A_Unified_Model_To_Map_Perceive_Predict_and_Plan_CVPR_2021_paper.pdf#page=5)已有空间插值和流入概率的并集计算。[UniAD 的 Occupancy 头](https://github.com/OpenDriveLab/UniAD/blob/main/projects/mmdet3d_plugin/uniad/dense_heads/occ_head.py#L393-L402)可用 track 分数乘逐实例概率后取最大值。 | **部分重合。** [UniAD 运动头](https://github.com/OpenDriveLab/UniAD/blob/main/projects/mmdet3d_plugin/uniad/dense_heads/motion_head.py#L169-L186) 的这一代码路径筛选车辆，链接是动态 main，不能据此声称它在行人上验证过我们的时间事件。 |
| 把当前状态不确定性传给运动预测 | [Propagating State Uncertainty Through Trajectory Forecasting，ICRA 2022，表 IV](https://arxiv.org/pdf/2110.03267#page=6)用真实检测跟踪输入传协方差。nuScenes 车辆三秒 NLL 为 0.61 到 0.57。[跟踪不确定性研究，ECCV 2026 研讨会，式 1–6](https://arxiv.org/pdf/2608.30899#page=5)聚合关联权重、条件方差与候选间分散。 | **已有直接及局部先例。** 测量归属、相对运动误差和感知误差是否需要保留联合分布，必须打赢边缘相同的乘积分布、单峰矩匹配和便宜校准。 |
| 保留不同起点、在固定数量内重新分配路径 | [DeTra，ECCV 2024，附录 D](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/12207-supp.pdf#page=7)讨论把多假设扩展到当前检测时刻。[多种跟踪历史，IV 2022](https://arxiv.org/pdf/2110.09481#page=5)通过多假设与聚类压缩表示不确定性。[DenseTNT，ICCV 2021](https://arxiv.org/pdf/2108.09640#page=7)已有固定端点预算下优化漏失或距离的思路。 | **部分重合。** 讨论、压缩和端点优化均不能直接证明在真实误差下提高整条轨迹命中。本轮常规几何去重、保留第一名、相同末端逐步移开的对照已经很强。 |

这一轮比较的是**对同一批真实输出，只换一个权重，是否就能改变对跨时刻相关性的判断**。本轮能构造并实测这个反例。论文已有公式足以解释其中很大一部分，不能由此声称新预测机制。最可信的论文用途是明确哪些评价会把一个本来用于排序的分数解释成概率，补齐与作用范围相同的对照。

SparseDrive 的 [中心质量损失](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/projects/mmdet3d_plugin/models/detection3d/losses.py#L74-L82) 用预测中心到目标中心三维距离的负指数作监督。[检测解码器](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/projects/mmdet3d_plugin/models/detection3d/decoder.py#L55-L103) 将其乘到类别分数后重排。原始排序目标和占据事件有不同含义。[Multivariate Confidence Calibration for Object Detection，CVPRW 2020，式 1](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w20/Kuppers_Multivariate_Confidence_Calibration_for_Object_Detection_CVPRW_2020_paper.pdf#page=3)也说明校准依赖匹配定义。

- [相机几何与传感器先例](geometry.md)、[过去测距和滤波](temporal.md)、[回波归属与空关联](association.md)、[光束反证](rays.md)分别记录正文位置与限度。检索表覆盖前三项，射线方向的九条来源在正文中列出。它们是阅读记录，涉及后续试验的建议以本轮最终结果为准。
- 补查公开论文正文、作者主页、会议论文集与官方仓库，沿用 *temporal correlation occupancy probability over time*, *object existence probability overlap region*, *detector quality confidence calibration*, *occupancy flow pedestrian calibration* 等数学等价写法。还反查了空间预算下的集合优化与时间并集积分。保留最直接的反例，未对整个领域重新查重。未核实所有机构内部实现、付费版本的逐页差异或全部新预印本。
- 原问题中的朝向、模板、地图、关联、漏检、梯度冲突等未在本轮重训。既有监督头对照见同级 `PnP_Candidate_Scoring/README.md`。本轮的否定只涉及列明的输出、代理信号和低成本操作。
