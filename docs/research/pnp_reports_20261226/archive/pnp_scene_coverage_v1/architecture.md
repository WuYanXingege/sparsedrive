# 冻结边界与场景接口

本次以 acd78a57898bd015c994b99d23c92de6d2450dc0 的 SparseDrive-S 为固定模型。projects/mmdet3d_plugin/models/motion/motion_planning_head.py 在时序、检测和地图交互之后构造最终 motion_query，形状为 [1,900,6,256]。最后一次 refine 的输入钩子读取 Q，motion_blocks.py 中 motion_reg_branch 最后一个 Linear 的输入钩子读取第二个 ReLU 输出 H。二者均为 FP32。检测、地图 bank 和 instance_queue 按原生语义推进，SceneReset 在每个首帧清空历史。新解码器不写回这些状态。

原生 topk 按实例最大类别 sigmoid 选择检测 50/900 和地图 10/100。附带 arange 取得同次原行号，核对特征和 anchor_embed。地图使用预测的 20 点折线，不展开类别。检测解码另按质量重排到 300 行，通过唯一预测 ID 反查原行，核对框、类别、分数、轨迹与模式分数。只按 raw_row 排除检测自身，不按 GT 或速度过滤。预测行的分数、查询和六模式顺序完全保留。

新增读取限定于当前帧场景池。kmeans_motion.py 已累加相对轨迹，get_motion_anchor 已按预测类别选择并旋转到 LiDAR，故只加一次当前检测中心。取第 4、8、12 步的路径点；邻居和地图不随时间外推。距离、置信度及空上下文权重决定显式读取。其余时序信息均来自原生冻结网络。

|层|每模式输入与输出|参数|
|---|---|---:|
|det / road|分别 257 → 32，三个时刻共享|16640|
|scene|192 → 96|18720|
|query|LN 256 → 96|25184|
|fuse|288 → 128|37248|
|copied|256 → 24|6168|
|extra|128 → 24 无偏置|3072|

总计 107032。ArmB、ArmD 在非线性 scene 之后沿模式求均值并广播，ArmC、ArmF 保留各自摘要。query 仍按模式区分。分类与 ID 冻结。只训练表中层，梯度到冻结输入截止。extra 初始为零，第一步场景通路的参数梯度为零，之后用实际分支范数验收。I0 同步置换、I1 滚动摘要、I2 按置信度和原行号排定供体后在源内移位、I3 仅共享化。I2 保留空间权重及权重总量，自身同时从供体与接收者中排除。

在线验收将独立头的增量写入末级回归输出的副本，再调用原生 motion_decoder.decode。核对首帧和非空历史帧各 300 行。规划碰撞重评分可读取运动几何，故不继承 A0 规划成绩。PLANNING_NOT_EVALUATED。
