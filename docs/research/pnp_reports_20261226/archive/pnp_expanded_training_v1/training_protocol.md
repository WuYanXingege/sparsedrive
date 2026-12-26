# Expanded Stage-2 Baseline Training v1

起点为 bea1825d3d2cbaf1ac374d38944ec8544ee10d11。模型为原始 SparseDrive-S Stage 2，Stage 1 权重初始化，两个正式 seed 为 0、1，单卡顺序执行。官方 Stage 1 具有上游完整数据预训练背景，本轮训练的数据角色为 T2 子集。

按官方 train 筛选，排除 S0/S1、mini_val 和 H1 等已用验证场景及其录制。地点按字符串顺序轮转，各地点录制及场景按 SHA256(T2_expanded_v1|token) 升序。每个录制先选一场景，录制覆盖后补足场景。已有验证通过的 S1 训练载荷优先复用以满足磁盘预算；这种获取成本优先级在训练开始前登记。所有场景全局时间窗保持严格大于 4 秒的间隔。

Stage 1 的 SHA256 为 〔校验值略〕。原始模型实际加载 1,179 个张量，允许缺失清单从真实模型结构生成，共 145 个原始运动/规划张量。缺失项、意外项和形状逐项核对。检测、地图 anchors 沿用 Stage 1；运动、规划 anchors 复用已归档的官方构造数组。各 seed 在独立新进程按自身 seed 初始化新增原始模块。

microbatch 为 1，累积 48，AdamW 基础 LR 3e-4、backbone 倍率 0.1、weight decay 0.001，梯度裁剪范数 25。保持已工作的 MMCV FP16/AMP 路径，初始累计 scale 1536。目标更新尝试 floor(10×4034/48)=840，对应 40,320 微步。warmup 为 round(840×500/5860)=72 次更新，比例 1/3，cosine min LR ratio 为 1e-3。LR 按已成功优化更新计数；AMP 跳步会减少最终有效更新，微步预算保持固定。这是子集日程适配。

图像 backbone 设置 norm_eval=True，使已加载 BN 的 running statistics 固定，affine 正常参与优化。新运动预测 BN 正常训练。这是单卡微批训练的预设工程选择。每帧检查 BN 模式，核验 backbone 缓冲区未改变。

每次前向前核对真实 token、scene、dataset sequence group、索引与时间。首帧、新场景、新组、索引跳转或不连续时间会清空 detection/map banks、motion/planning queue 和 temporal DN。连续组内正常传递缓存，缓存不得保留计算图。记录每微步实际样本、组及重置原因。

只运行一次 192 微步短跑，检查真实任务损失、预测损失对检测特征/参数的梯度、AMP、边界重置和 BN。正式训练在两个独立进程重新从官方 Stage 1 初始化。短跑不生成完整 checkpoint。

每 96 个更新尝试及训练结束，在完整累积边界保存模型、optimizer、AMP scaler、成功更新数、LR 状态、RNG 和 sampler 已消费进度。先写本轮临时文件，完整重载验证后原子改名，随后清理该运行目录内的本轮旧滚动权重，每组保留最新一份，最终权重保留。

恢复通过已工作的单卡恢复入口，核对 seed、累积窗口与预算，并在下一个完整 sequence group 开始。明确记录 sampler 跳过帧、缓存清空及 worker 重建，恢复不保证逐位一致。不得根据 H1 分数挑选 checkpoint。

每个 seed 的最终权重分别在固定 S1 和 H1 各执行一次 scene_reset 推理与原生评分。A0 与旧 A_384 使用同配置语义、清单、输入顺序、原生评分器和 scene_reset 的已封存结果。H1 为 previously evaluated holdout，已用于指导本轮训练方向。

全部原生多任务指标使用完整各子集的评测输出。共同 GT 采用同帧同 GT、同类、score≥0.2、XY≤2 m 的独立一对一匹配，完整十二步未来、六模态，minADE/minFDE 独立取最优模态。两组 A_T2 各自直接减共享 A0，按 recording log 配对成簇 bootstrap，2,000 次、seed 0，采用目标加权均值，少于两个贡献录制时区间缺失。S1 录制有限的局限逐项报告。

比较初始化、训练数据、BN 和时序协议都不同的完整训练方案，其差异无法单独归因于其中一个因素。两个 seed 完成既定预算、状态审计和全部评分后才能记录 EXPANDED_STAGE2_BASELINE_TRAINED，性能结论另依据真实指标。完成本轮后停止。

长任务由本轮专用临时用户服务执行。服务完成后自动回收，日志和本轮资产持续保存在运行目录。下载交接发生在已完成包的 CRC 收据之后，交接时尚未闭合的 HTTP 请求继续计入上界。

下载失败时，先核查 download_manifest.json 的响应体、未决预约、缺失成员与预算，再执行同一 t2_fetch fetch 入口。训练中断时，检查对应 seed 的 latest_checkpoint.json，使用 run_t2 入口继续；它将向原生训练 CLI 传入已登记 checkpoint 的 --resume-from。已完成的短跑、正式训练和评测阶段通过本轮完成收据跳过。遇到未登记的中断预测目录时先检查完整性，保留可验证的成功产物后继续。

正式日程的独立 hook 核对已实际完成，未调用 optimizer.step。840 个更新位置、40320 微步预算和 72 次 warmup 均通过核对；重复相同成功更新计数时 LR 恒定。具体数值保存在运行目录的 schedule_check.json，最终实验清单登记该项证据。
