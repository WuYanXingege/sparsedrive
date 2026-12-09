# 对象内部的当前与未来联合细化

A 走 SparseDrive-S 原始检测、地图、运动和规划路径。J_uni 和 J_bi 各增加一套帧内联合细化模块，参数集合、输入和输出、两条残差、粗预测监督和原生任务监督相同。两组使用相同形状的布尔注意力掩码。J_uni 屏蔽 current 行对 12 个 future 列的读取，J_bi 开放这 12 项。两组的 future 行均可读取所有 13 个 token。 [联合模块](../../../projects/mmdet3d_plugin/models/joint_pnp/joint_refinement.py)

## 粗预测和坐标

原生检测头在最后一次 refinement 前将全部普通 query 的特征、anchor 和上层分类 logits 传给回调。DN query 继续走原路径。粗预测用预测类别选取原生六模态 motion anchor，按原生方法使用当前预测框的朝向将 anchor 旋转到当前 LiDAR 坐标系。原生 motion anchor encoder 编码各模式终点，加上当前检测特征和原生检测 anchor embedding，形成六个粗预测 mode query。共享最终原生 motion refinement 的分类及回归子模块，产生六个分类 logits 和每模式十二步二维位移。该分支只计算张量。它的输入包含当前检测状态，完整运动头另外拥有时序队列、地图及对象交互。 [原生运动头](../../../projects/mmdet3d_plugin/models/motion/motion_planning_head.py) · [共享回归及分类分支](../../../projects/mmdet3d_plugin/models/motion/motion_blocks.py)

数据转换将目标轨迹写为沿当前 LiDAR 轴的逐步位移，第一步相对当前框中心，后续各步相对前一时刻。显式交互使用前两步，约对应 0.5 s、1.0 s。沿时间轴累计粗预测位移一次，再加上 refinement **之前**的 anchor 中心，得到当前 LiDAR 坐标系内的两个位置。此处只对 motion anchor 进行原生朝向旋转，回归输出已经沿 LiDAR 轴表达。粗预测监督始终接收原始十二步位移，最终解码继续使用原生轨迹与最终框。 [数据转换](../../../tools/data_converter/nuscenes_converter.py) · [原生 motion target](../../../projects/mmdet3d_plugin/models/motion/target.py) · [原生 decoder](../../../projects/mmdet3d_plugin/models/motion/decoder.py)

## 帧内交互和原生输出

每个对象的 current token 由当前检测特征与当前 anchor embedding 拼接后线性投影得到。每个 future token 相加粗预测模式特征的投影、预测位置的二维正弦编码、对应步的可学习时间编码。以对象作为 batch 维的一部分，输入形状为 `[B×N,13,128]`。一层四头自注意力后接宽度 256 的 GELU 前馈网络，两处采用残差和逐 token LayerNorm，dropout 为零。输出的 current token 通过零初始化投影生成检测特征残差。回调返回原 anchor，唯一一次原生最终检测 refinement 负责分类、框与 quality。 [检测回调和联合头](../../../projects/mmdet3d_plugin/models/joint_pnp/joint_pnp_head.py)

正式运动与规划共享一次原生 forward。在最终运动 refinement 前，将六个原生 motion query 投影至 128 维，以四头 cross-attention 读取同一对象的全体 12 个已细化 future token。通过零初始化投影将读取结果加回原生 motion query。所有模式共享这套投影，粗预测与正式预测的 mode 下标无需匹配。规划 query 保持原有计算。联合模块只持有本帧局部上下文，原生 InstanceBank、跟踪 ID 和 InstanceQueue 继续负责跨帧状态。该路径的模型参数没有注册原生模块别名。

## 原始与辅助监督

原始检测、地图、运动、规划及深度监督沿用已有配置。完成原生检测匹配后，通过同一个普通 query 匹配索引及原生 motion sampler 计算粗预测损失。原生 sampler 为粗预测自身挑选最接近有效 GT 轨迹的模式，并沿用原始有效未来 mask、前景计数和归一化。粗预测分类与回归各乘以 0.25，分别以 `coarse_motion_loss_cls_0` 和 `coarse_motion_loss_reg_0` 记录。未来 GT 只在损失中使用。两个新增残差的查询平均 L2 范数单独记录，不参与损失反传。新增参数在 CPU 随机状态保存／恢复范围内构造，以保持后续原生初始化和增强随机流一致。

## 已有工作和本轮问题

DeTra（ECCV 2024）把当前检测姿态与多模态未来路径统一为轨迹细化。BridgeAD（CVPR 2025）把历史预测及规划的多时刻查询按时间对齐，分别用于当前感知和未来运动规划。ForeSight（ICCV 2025）在流式检测和预测中共享查询记忆，将多假设预测队列供检测使用。MASAR（ICRA 2026）沿过去运动假设采样视觉特征，以外观信息细化过往轨迹并条件化未来预测。已有研究覆盖联合细化、历史反馈和运动引导的视觉取样。本实验固定辅助监督、运动条件化与参数量，仅检验一条帧内读路径在当前 SparseDrive-S 开发集上的效果。[DeTra](https://waabi.ai/research/detra) · [BridgeAD](https://arxiv.org/abs/2503.14182) · [ForeSight](https://arxiv.org/abs/2508.07089) · [MASAR](https://arxiv.org/abs/2602.13003)
