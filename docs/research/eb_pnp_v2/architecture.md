# EB-PnP V2 与 ORBU

V2 以 V1 的完整模型 D 为起点。MPBM 继续缓存每实例六条模式、预测方差和稀疏特征。检测最后一次 refinement 前的 ORBU 更新后验。检测残差和 BCMD 使用同一组后验权重，最后只把当前帧最终预测写入缓存。原有地图、运动与规划接口及检测监督沿用 SparseDrive。 [ORBU](../../../projects/mmdet3d_plugin/models/belief/orbu.py) · [主模型入口](../../../projects/mmdet3d_plugin/models/belief/eb_pnp_head.py)

## 检索、证据和历史正确率

`anchor_valid` 检查原生检测 anchor 的 XYZ 是否有限。合法 anchor 支持 12 m 的候选检索，即使几何或视觉似然被禁用，也沿用此边界。anchor 不可用时，以原生时间查询 ID 连续性或类别与特征相似度筛候选，候选集合仍受有效历史掩码和三候选上限约束。关联 softmax 包含可学习的 null 项。

`geometry_evidence_available` 控制对角高斯似然及 Kalman 型更新。`visual_evidence_available` 指当前查询与历史模式在六路相机投影的有效匹配。它独立于几何似然，由坐标合法性、正深度、图像范围和实验干预共同决定。缺失通道在 log-likelihood 中贡献零，同时记录掩码。两种证据都缺失时保留历史均值及其条件模式概率，并给有效历史的对角方差加 0.25 m² 后限幅。

ORBU 用当前和历史的特征、类别一致性、历史年龄、存在性和方差估计无额外似然时的关联与正确概率。一个无偏置的 `Linear(5, 2)` 学习观测对两类 logits 的增量，输入包括有效几何下的对数似然、最近距离和几何可用标记，以及视觉似然与投影支持比例。缺失通道的增量输入置零。初始化使用零权重，训练由原关联与正确性监督更新。V1 的固定 `-0.8 × max(distance−0.75, 0)` 项未进入 ORBU 的正确率公式。

## 反馈决策

设关联概率为 `A`，历史正确概率为 `g`，候选内的条件模式概率为 `π`。ORBU 用下式计算实际反馈。

```text
evidence = (geometry_available + visual_available) / 2
uncertainty = prior_xy_variance / (prior_xy_variance + 2)
ambiguity = 1 - max(association_including_null)
cost = 0.45 + 0.35 × (1 - evidence) + 0.2 × uncertainty
       + 0.15 × (clipped_age / 1.5 + ambiguity)
utility = g - (1 - g) × cost
c = (0.45 + 0.55 × evidence) × sigmoid(3 × utility)
w = A × g × c × π
history_mass = sum_candidate,mode(w)
```

`c` 是有界决策代理，随 `g` 单调增加。在完全缺少额外证据时，`c` 仍允许真实反馈并有 0.45 的包络上界。反馈总质量保留实际权重，方向归一化之后再乘一次总质量。`c` 不替代存在性、正确概率或历史模式分布，也不估计真实经济风险。没有有效候选时 null 为 1，反馈为零。

## 监督与缓存

按训练 seed 和 microstep 用独立随机流选择 `clean`、仅视觉缺失、仅几何缺失、全部缺失、几何历史扰动、身份扰动和缺失加历史扰动。共用当前 backbone 特征与原生最后一次细化前的查询。受扰读取视图只参与 ORBU 关联和正确性的训练。两类原有损失在有标签的受扰帧上各取干净与受扰视图均值。干净分支负责实际检测、运动、规划以及写入原生检测缓存和 MPBM。每帧只有一次完整 backbone、检测、地图和运动前向。

正确性沿用原阈值。同 GT 身份且至少一个有效先验模式距当前 GT 中心不超过 1.5 m 为正例。历史身份来自训练时给已提交原生预测做的匹配，未知身份不作为正确率负例。人工干预只改变读取视图，由身份和几何误差确定标签。GT 和干预标签均不输入 ORBU 推理。 [读时干预](../../../projects/mmdet3d_plugin/models/belief/orbu_interventions.py) · [损失与标签](../../../projects/mmdet3d_plugin/models/belief/belief_losses.py)
