# 从图像到评分

1. T2 沿用 [训练配置](../../../projects/configs/pnp_expanded_training/train.py) 与原迭代采样、增强。训练只去除不参与冻结特征提取的点云、深度、矢量地图与自车监督准备。显式给冻结 head 的是图像特征、投影、时间、自车状态和坐标元信息。官方模型处于 eval/no_grad。每个 seed 的八个头读取同一批已 detach 特征。
2. [训练入口](../../../reproduction/omsia_train.py) 使用原检测后处理。按唯一非负 ID 将解码行映射至对应 anchor，逐行核对 XY。场景、采样组或时间跳转即清空，旁路只持有此前同场景的 8 帧。验证按 [原清单](../pnp_full_validation_v1/dataset_manifest.json) 逐场景串行，150 次边界事件含首帧。检测与地图 bank 各 get/cache，queue 的 get、cache_motion、cache_planning 以及原 head 均各调用 6019 次。
3. [状态构造](../../../reproduction/omsia.py) 先按当前类别与分数匹配，再构造 P/V/H。标签未来在状态接口之外读取。训练损失不回写 bank。原生队列包含当前帧及最多三帧过去，OME QueueReader 只读其有效长度作参照。四步和八步 H_det 使用相同原生 ID 在解码行旁路回查，可能不同于原队列内部可见性。
4. [验证](../../../reproduction/omsia_eval.py) 完整运行所有 300 行，由原 motion decoder 解码。每帧检查轨迹、六模式分数、受保护张量版本。1,805,700 行中评分阈值留下 119,063 行，按 token 与行号压缩存放，无需缓存图像金字塔。19 份输出排除轨迹、规划分数及最终规划后，检测、类别、ID、地图、模式分数等共同字段的 SHA256 均为 `6e2bc588ca01dbb864695cf1f8a4cd2476b74026eb3ede34b89fcec779d4b53d`。各参数和 buffer 前后相等，见 [前向凭据](shared_forward_audit.json)。未重算规划或单独的检测、跟踪、地图分数。
5. [评分](../../../reproduction/omsia_score.py) 用继承的 upm_epa.prepare、原 format_motion_results 及 NuScenesEval 完成检测范围、点数等过滤，映射原行号后只换轨迹。保留 decoder 的 cls_scores 原排序行为，运动格式化取 box.score ≥0.2。原生 car 合并 car、truck、construction_vehicle、bus、trailer、motorcycle、bicycle。调用原 evaluate，再以两张占用表独立核对 EPA。原生 ADE/FDE/MR 来自 calc_tp，不能与固定行均值混同。
6. [固定目标](../../../reproduction/omsia_collect.py) 用严格单类 car、pedestrian，按同 token、同 GT 行和同实例复核。共同完整未来分别 17,124 和 6,581 次观测。GT 位移累和加当前真中心，预测用解码后的绝对 XY。六模式各自算平均距离、最后有效距离、最大距离，分别跨模式取最小值，第三项大于 2 m 记 MR。部分未来单列，仅计有效步。无未来不进入共同误差，仍留在原生评分。
