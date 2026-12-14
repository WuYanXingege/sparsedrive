# Frozen Prediction Refinement · Full Validation Assessment v1

固定起点 7526f4d267b79e0bdaab364a156eea84532e2b33。此文件首次提交即为预注册，SHA 另记入最终实验清单。问题仅为两份已有普通残差模型能否在完整官方验证集上改善相同的冻结预测基线。禁止训练、调参、更换权重、子集替代和挑选重复推理。

## 数据与历史角色

官方 v1.0-trainval 的全部 150 个 val 场景，6,019 个关键帧，18 个录制。以官方场景名确定集合，再按 token 核验。复用 H1 排除台账（mini、S0、接口检查、S1、定性与机制运行），加入 H1 和全部 T2 训练场景，逐个追溯至官方录制。后来的 GDC、OME、MomAD 和 VCM 沿用这些集合。先判定曾用验证场景 D_seen，再判定新场景但曾用录制 D_new_scene，剩余为 D_new_log。三组互斥，录制可能在前两组重复。T2 的全部 49 个录制与完整 val 交集为空。官方上游可能使用 val 选模。完整 val 不具备全新独立测试集的角色。仅 2 个新录制不足以确认独立泛化。

沿用原转换器与原有 CAN、地图、标定、轨迹掩码和 sweep 元数据。只补全六相机和 LIDAR_TOP 关键帧及所需 CAN。复用 H1 流式读取，完整下载包校验长度、gzip EOF/CRC 与分段 ETag，公开 MD5 清单差异如实保留。逐成员核验 SHA256。新增 HTTP 响应体限 45 GiB，包括重试，另留 64 MiB 安全量。新增落盘限 60 GiB，其中 /home 盘最多 59 GiB，工作盘始终保留至少 8 GiB。禁止新整包落盘。恢复命令见最终 README。

## 共享流与对照

固定三份权重见 frozen_models.json。严格加载官方 A0，R0/R1 来自 GDC 原始 R 的 20160 微步终点。单卡 batch 1，eval、no_grad，原生 packed CUDA，先后核对参数和 buffer。沿用 OME 共享路径，逐帧只执行一次原生模型与一次时序读写，额外两次只做冻结残差及解码。检测框、分类分数、ID、地图、六模态分数和原始规划候选均共享，仅 agent 轨迹与碰撞重评分后的规划分数和选择可变。每帧核对共享张量，按 OME 规范摘要，并在三次评分输入重组后复核。原生 cls_scores 未随中心度排序同步置换的细节按原实现保留。

显式 scene_reset 清空检测与地图 bank、DN 和运动队列。以场景名排序，每个场景沿 sample 链依次读取。用 token 对回原始时间排序评分。实际全局时间排序已经核对场景连续性和未来框长度。无间隔筛除。该协议比作者 legacy 路径多显式重置，不以本轮报告替代作者论文原分数。

## 统计与决策

三组均用原评测器在完整 S2 上独立评分。EPA_macro 等权平均原生 car 与 pedestrian EPA。子集只分析共同目标，完整 val 评分器不直接支持在完整 GT 根内任意切分。共同 GT 仅严格 car、pedestrian，各帧对共享预测做一次同类匈牙利匹配，decoded score ≥0.2、当前 LiDAR XY 距离 ≤2 m，随后要求 GT 未来 12 步完整。每帧每个 GT 行一次。六模态 minADE、minFDE 分别独立取最优，MR 为最优模式的最大逐步距离超过 2 m。按原始未舍入误差的差值符号计算改善、恶化与持平比例。R0−A0、R1−A0 对同一目标直接相减。按实际贡献的 log_token 成簇有放回抽样 2,000 次，seed 0，目标加权，95% 分位区间。少于 2 个贡献录制不估区间。区间不代表整体 EPA 的不确定性或重训方差。

预设通过条件为完整 val 上两次 EPA_macro 差均正，均值 ≥0.003，各 seed 每类 EPA 下降不超过 0.005；共同 GT 轨迹误差有一致支持，按两类、两 seed 的 minADE 和 minFDE 方向共同判断，并报告 MR 及区间；检测、跟踪、地图共享字段与汇总一致；完整披露规划 L2 和碰撞变化。全部满足记 FROZEN_REFINEMENT_BENEFIT_SUPPORTED_ON_FULL_VAL，否则记 FROZEN_REFINEMENT_BENEFIT_NOT_ESTABLISHED_ON_FULL_VAL。这是开发筛选标准，不作显著性检验、结构创新或独立确认的结论。
