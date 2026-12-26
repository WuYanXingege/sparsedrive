# 真实后缀与梯度边界

固定 d77c26def76280d2f3aea060241245de40aa4c33。RUN/src/original 是 git archive 导出的项目副本。reproduction/facs_export.py 从 full_accept.py 取得 resolved_config.py 和 frozen_models.json。实际配置三轮七操作后在索引 21 refine。实际 A0 检查点 SHA256 为 〔校验值略〕。只实例化 MotionPlanningHead 中的运动模板、编码器、最后运动回归和分类头。训练预测未使用规划分支。

- projects/mmdet3d_plugin/models/motion/motion_planning_head.py 第 158–189 行按类选择模板，预测框 detach，按 LiDAR XY 逆时针旋转，末点正弦编码与 motion_anchor_encoder 形成模式项。类别 8 为行人。模板 [10,6,12,2] 与 data/kmeans_eval/kmeans_motion_6.npy 的 FP32 最大差 0。行人六末点长度约 9.000、0.134、4.229、7.230、6.988、16.820 米。
- motion_blocks.py 第 68 行 predict_motion 遵循 [N,10,6,256] 查询，分类 [N,10,6]，回归 [N,10,6,12,2]。head.motion_plan_head 下共 23 个 tensor 严格加载。motion_anchor_encoder 的两个 Linear 均为 256→256，回归 256→256→256→24，分类 256→256→256→1。原生 sigmoid 仅供核对。
- 按 cache_schema 读取 X 前 300 行。键为录制、场景、样本和原查询。附加行用 raw 映射回 j，逐元素核对 X。训练用原始 train.g 在实际 get_ann_info 的有效标注行寻址，使用绝对目标 train.target，按附加行 u 排序。每来源场景生成独立训练视图，供其余四个外折使用。模型只读本折包，留出行按 j 排列。严格标签另存于 meta，仅在封存后评分与干预使用，训练前基线核对只检查冻结原值。R 在 keep 内二次查表。
- src/bridge.py 调用原生层。q0 是 X[:,524:2060] 的六模式最终查询。q(a)=q0+E(R(θ+a)e)−E(R(θ)e)。F_raw 为检测中心加十二步增量累加。非零动作用 F_cache0 + F_raw(a) − F_raw(0) 的差分形式，零动作直接保持 A0 字节。每个动作交付同一角的六条轨迹，保留原分数与顺序，重解码分类另存。GT 干预始终减原检测角重放零点。
- 每一角对对六模式构造 12 步平方距离均值，6×6 匈牙利赋值再取六项均值，以最大值与 0.0025 的较大值归一化。输出模式不重排。角度代价是 (1−cos Δθ)/2。令 p 为网络 softmax，R=Cp+0.01·1[a≠0]，pi=softmax(−R/0.08)。r 是相对零角 minADE 的差除以 0.20 并截断到 ±2。部署采用最小 R，优先原动作序。
- src/implementation 为原包，src/runtime 的训练副本添加每步参数变化与 Adam 计时。A/B/D 32→64→32→10，4522 参数。U 输入再加 100 个代价，10922 参数。C 共用 A。训练折标准化、裁剪、圆周插值及梯度规则见 protocol.md。无 AMP 或阈值搜索。每折真实批的 D 未来项梯度范数在 0.1044 至 0.1495 之间。中心差分、NumPy 初值、损失、各层梯度、一步 Adam 对照均通过。保留 140 个恢复点。

部署入口 src/online.py 和 src/implementation/rahq_adapter.py 只读预测，不接收 GT。无行人保持原样，损坏历史槽清零，坏当前框保留 A0；非有限 q0 直接报错。无实际坏行，另在隔离副本注入异常测试。GPU 仅 FP32 后缀，决策 CPU FP64。旁路不写 bank、队列、检测、规划和地图。实际接口位置为缓存回放，未执行整网前向。
