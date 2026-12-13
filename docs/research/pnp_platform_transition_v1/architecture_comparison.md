# 七种架构中的感知状态与运动损失

这里把“当前感知状态”限定为产生当前分类、框、速度或下一次感知缓存的表征。预测器使用该状态、预测损失可更新其参数、预测内容直接参与下一次感知，是三种不同的联系。下表中的梯度指作者训练设计下按源码可达的路径，不是本轮反传测量。本轮全部只读推理。

| 工作 | 当前状态怎样形成 | 运动损失的路径与边界 | 模式与不确定性 | 历史视觉证据 |
|---|---|---|---|---|
| SparseDrive | 实例特征与 anchor 迭代，经图像可变形聚合、时序交互和框细化 | 经对象特征与 anchor 编码可到当前感知和视觉主干。类别选择离散，运动模板旋转使用分离的框。历史写入截断 | 多个运动模板共享当前检测实例。置信度、质量与多条未来不等于当前运动状态的联合后验 | 当前图像特征与过去实例摘要。预测阶段不回查历史图像金字塔 |
| MomAD | 3 秒发布配置保留上述检测路径，另在自车规划中使用前帧规划状态 | agent 分支经当前特征及 anchor 编码回传。规划缓存分离，细化损失与 agent 损失需区分 | agent 共享检测状态。自车候选和历史查询不提供逐 agent 运动不确定性 | 查询和缓存，未发现本配置为 agent 重读历史图像 |
| BridgeAD | 新增历史运动到当前检测的细化，再进入预测规划 | 当前实例和重编码的 anchor 可达。跨帧状态队列分离，局部存在只读副本 | 保留多步预测查询，但历史进入检测时取对应时间步并在模式间平均，再给出一个细化框 | 读取既往预测与实例表征，不回放历史相机图 |
| ForeSight | 过去预测到当前时刻的候选参与检测初始化和交互 | 论文的当前检测查询可被预测器读取，梯度截断及跨帧图未由正式实现验证 | 多假设预测记忆可保留备选位置。一次检测仍产生供多模式使用的当前锚点 | 历史预测和检测查询与当前图像 token 融合 |
| MASAR | APR 在检测解码时沿多条候选过去轨迹采样并检验外观 | 论文的 PFD 可学习当前对象及过去运动表示。硬选索引的梯度处理未核验 | 候选外观加权更新对象，最高分过去轨迹及运动查询进入下一轮。未来查询读取该过去状态 | 明确重读历史 BEV 特征，PFD 不直接访问场景级特征 |
| DriveTransformer | 多任务查询每层读取传感器、任务和时序 token，层内同步解码 | agent 轨迹头可经当前查询到传感器表征。若干参考点和类别显式分离，历史 top-k 缓存分离 | 每个 agent 查询加模式向量，当前检测表示共享 | 跨帧读取任务记忆，传感器交互直接读当前输入 token |
| HAT | 显式运动模型生成多套历史对齐提案，参与当前感知解码 | 核查的 DiffusionDrive 变体可经当前实例和 anchor 编码回传。最终跨帧 bank 写入分离 | 多个运动对齐假设在中间层存在，混合后提供当前实例。对齐权重不等于校准后的速度后验 | 缓存实例、运动对齐和当前视觉特征，未见按未来模式保留历史图像对应关系 |

## 主要实现依据

### 1. SparseDrive

[原论文 §3.2–3.4](https://arxiv.org/abs/2405.19620) 将对称稀疏感知与并行运动规划组合。本项目固定版本的 [检测头](../../../projects/mmdet3d_plugin/models/detection3d/detection3d_head.py#L348) 细化后再次编码 anchor 并输出 instance_feature、anchor_embed。运动头在 [模式初始化](../../../projects/mmdet3d_plugin/models/motion/motion_planning_head.py#L158) 中取离散类别并把框旋转路径分离，但在 [构造模式查询](../../../projects/mmdet3d_plugin/models/motion/motion_planning_head.py#L332) 时还加上当前特征和几何编码。不能因一处 detach 就断言预测损失完全无法影响感知。[InstanceBank](../../../projects/mmdet3d_plugin/models/instance_bank.py#L195) 与 [InstanceQueue](../../../projects/mmdet3d_plugin/models/motion/instance_queue.py#L151) 的分离写入也不等于当前帧无梯度。这里讨论原模型，OME 实验的冻结训练协议另计。

### 2. MomAD

[论文 §3](https://arxiv.org/abs/2503.03125) 的重点是用历史规划增强自车轨迹连续性，包含基于 Hausdorff 距离的 TTM、历史上下文交互和实例扰动。核查的是作者 [3 秒配置](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/configs/MomAD_small_stage2_roboAD.py#L147)，其中 denoise 操作被注释。[检测头](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/detection3d/detection3d_head_roboAD.py#L288) 中存在实现不代表该分支实际启用。agent 的 [旋转与模式生成](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L175) 以及 [当前特征相加](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L497) 与 SparseDrive 路径相近。

有三处影响研究解释的差异。[匹配函数](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L337) 对输入分别累计后计算逐步欧氏距离之和。前帧输入在评测时已经累计过，不能直接称为论文的 Hausdorff 算子。[规划状态使用处](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L575) 在条件满足时临时构造 [NextTokenPredictor](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/next_token_prediction.py#L26)，其 LSTM 沿候选序列处理加权查询，未见该动态对象作为持久模块进入 checkpoint。[输出](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L620) 同时保存初始和 refined 字段，而 [默认规划解码器](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/decoder.py#L130) 读取初始字段。本轮保持作者路径，不替换成研究者自行选择的输出。详见[本机核验](momad_reproduction.md)。

### 3. BridgeAD

[论文 §3.2–3.4](https://arxiv.org/abs/2503.14182) 把预测和规划按未来时间步组织，下一帧可取落在当前时刻的片段。[主头](https://github.com/LogosIntelligenceLab/BridgeAD/blob/fd6c13f760a3c10269888247b5cf8ed7a59dc64d/projects/mmdet3d_plugin/models/sparsedrive_head.py#L66) 的 use_motion_for_det 路径会进入 [MotionForDet](https://github.com/LogosIntelligenceLab/BridgeAD/blob/fd6c13f760a3c10269888247b5cf8ed7a59dc64d/projects/mmdet3d_plugin/models/motion_for_det_head.py#L204)，重新计算框、分类与质量，再编码 anchor。[StateQueue](https://github.com/LogosIntelligenceLab/BridgeAD/blob/fd6c13f760a3c10269888247b5cf8ed7a59dc64d/projects/mmdet3d_plugin/models/motion/state_queue.py#L153) 分离写入，且在 [对齐当前时间步](https://github.com/LogosIntelligenceLab/BridgeAD/blob/fd6c13f760a3c10269888247b5cf8ed7a59dc64d/projects/mmdet3d_plugin/models/motion/state_queue.py#L195) 时对运动模式取均值。它说明预测可以改变当前感知的前向结果，不能据此推导存在跨时间的全链路反传。[运动交互](https://github.com/LogosIntelligenceLab/BridgeAD/blob/fd6c13f760a3c10269888247b5cf8ed7a59dc64d/projects/mmdet3d_plugin/models/motion/motion_planning_head.py#L632) 还保留模式和时间两个轴。

### 4. ForeSight

指 Papais 等人的 [ICCV 2025 论文 §3](https://arxiv.org/abs/2508.07089)。检测从多个过去时刻对当前的预测中选 temporal queries，未来查询有历史候选并读取过去预测及当前检测。关键是预测记忆参与下一时刻的检测和无显式跟踪的流式推理。[作者主分支](https://github.com/TRAILab/ForeSight/tree/b9e9fa8d7b9870109f7f5a1f7300010d2846dd51) 仅见 README 与 LICENSE，标注代码待发布。另外检查了 [sd](https://github.com/TRAILab/ForeSight/tree/dc3b19c694eb542386c123a665642d365931c611) 和 [dual-head](https://github.com/TRAILab/ForeSight/tree/d598cd89a0e85fa5f424f57224a2a8b533caca13)，存在 SparseDrive 派生研究代码，未找到足以认定其对应论文正式配置的依据。上表按论文限定。

### 5. MASAR

[论文 III-C 算法 1 与 III-D](https://arxiv.org/abs/2602.13003) 最直接触及本项目的问题。APR 以多个候选回查过去 BEV，按外观兼容度聚合候选特征更新对象查询，同时选择最高分过去轨迹和运动查询递推。PFD 的未来查询结合对象信息、过去运动表示和显式轨迹，另有时间、模式和社交交互。提出历史特征回采、多条过去轨迹、外观选择或过去条件预测本身都不足以构成新的研究差异。[官方仓库](https://github.com/aminmed/MASAR/tree/eaa2a8e328f4fec76609b9eb526eb1306329d2dc) 的公开主分支只有待发布说明。不能据论文“可微”措辞推断硬选择和历史主干的具体梯度实现。

### 6. DriveTransformer

[论文 §3.2–3.4](https://arxiv.org/abs/2503.07656) 让任务查询直接接触传感器、其他任务和时序记忆。[解码层](https://github.com/Thinklab-SJTU/DriveTransformer/blob/19702015eb700e804bafb53e63b04571c7b8604a/adzoo/drivetransformer/mmdet3d_plugin/ours/drivetransformer_layers.py#L694) 中三类注意力承担不同职责。[位置编码和模式展开](https://github.com/Thinklab-SJTU/DriveTransformer/blob/19702015eb700e804bafb53e63b04571c7b8604a/adzoo/drivetransformer/mmdet3d_plugin/ours/drivetransformer_layers.py#L844) 对若干参考值调用 detach，再由 agent_query 加 mode_query 得到运动回归输入。[轨迹监督](https://github.com/Thinklab-SJTU/DriveTransformer/blob/19702015eb700e804bafb53e63b04571c7b8604a/adzoo/drivetransformer/mmdet3d_plugin/ours/drivetransformer_head.py#L1389) 可达共享 agent 查询，[跨帧记忆](https://github.com/Thinklab-SJTU/DriveTransformer/blob/19702015eb700e804bafb53e63b04571c7b8604a/adzoo/drivetransformer/mmdet3d_plugin/ours/drivetransformer_head.py#L851) 分离写入。该实现的任务和数据设置不同，本轮只比较表征，不比较分数。

### 7. HAT

这里取与 SparseDrive 直接相关的 [Rethinking the Spatio-Temporal Alignment of End-to-End 3D Perception](https://arxiv.org/abs/2512.23635)。论文的运动模型库包括静止、恒速、恒加速和两类转弯模型。作者公开的 DiffusionDrive 路径由 [get_mh](https://github.com/lixiaoyu2000/HAT/blob/4b23ba83e8fefccc9f751a540a9b7122a857d6ab/DiffusionDrive/projects/mmdet3d_plugin/models/instance_bank.py#L100) 创建多假设，通过 [temp_adaptmixer](https://github.com/lixiaoyu2000/HAT/blob/4b23ba83e8fefccc9f751a540a9b7122a857d6ab/DiffusionDrive/projects/mmdet3d_plugin/models/detection3d/detection3d_head.py#L331) 使用缓存和运动候选，再参与当前实例细化。区分层内 cache_temp 和 [帧间 cache](https://github.com/lixiaoyu2000/HAT/blob/4b23ba83e8fefccc9f751a540a9b7122a857d6ab/DiffusionDrive/projects/mmdet3d_plugin/models/instance_bank.py#L450) 的梯度边界。[运动头](https://github.com/lixiaoyu2000/HAT/blob/4b23ba83e8fefccc9f751a540a9b7122a857d6ab/DiffusionDrive/projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py#L665) 仍从同一对象状态展开模式。不能把不同运动模型数与未来模式数视为同一个维度。

## 怎样判断实质差异

检查信息来自哪一个时刻、第一次进入哪个状态、在哪一步被压缩以及哪些损失可以改变它。BridgeAD、ForeSight、MASAR 和 HAT 都有具体的感知形成路径。DriveTransformer 改变多任务读取传感器的方式。MomAD 的重点落在自车规划。此前本地 GDC、OME 的冻结修正发生于原生检测及运动表征之后。将同样的摘要再编码、替换注意力算子或加一个损失，无法单独证明感知保留了更多未来相关信息。需要一个能在相同视觉输入和参数预算下消除特定信息、又保留其他统计量的对照。
