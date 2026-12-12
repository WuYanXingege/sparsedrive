# GDC-PnP V1 固定协议

从 8a1e030da78a89bb8ae4b59f91073ad19b26b658 的 T2 清单与训练管线开始。A0 用 ckpt/sparsedrive_stage2.pth，SHA256 为 a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad。先验证 S1/H1 已保存的 A0 预测并离线替换原点。训练只用 T2 官方 train 的 4,034 帧。S1 为开发验证，H1 为 previously evaluated holdout，已参与设计选择。

同 seed 的 R 与 G 共享一个冻结模型和实际样本流，每帧一次 no_grad 特征提取和一次 SparseDriveHead，分别反传两个独立 adapter。相同初始化且各有独立 AdamW、GradScaler 和更新计数。原生模型全程 eval，保留原始 packed CUDA 和图像 FP16，adapter MLP 用 AMP，几何与损失用 FP32。去除不参与冻结前向和损失的点云深度与地图 GT 生成，保留原始缩放、裁剪、翻转、图像旋转、光度扰动、投影更新、目标过滤与序列内一致几何增强。3D 旋转恒为零。时序组沿用 T2 的 GroupInBatchSampler，场景、组、跳帧及恢复边界清空原生时序状态，连续帧正常传播。

一次 96 微步工程短跑后，从 A0 和全新 adapter 开始。依次执行 seed 0、1，每组 20,160 微步，微批 1，累积 48，420 次更新尝试。AdamW 基础 LR 0.0003、weight decay 0.001、裁剪 25。实际成功步数驱动 36 步线性 warmup（起始比例 1/3）与 cosine（最低比例 0.001），不填补 AMP 跳步。每 2,400 微步和终点存轻量可恢复状态。恢复从下个完整组开始，记录跳帧并重建预取，不能逐位恢复。只用最终权重。按 R0、G0、R1、G1 串行各评 S1/H1 一次，A0 复用，统一 scene_reset。八次完整推理为上限。

共同目标用同类、同帧同 GT 行、各模型独立匈牙利匹配、解码分数 ≥0.2、当前 XY ≤2 m、未来十二步完整，minADE 和 minFDE 分别在六模态取最小。按录制成簇、配对目标加权、seed 0 重采样 2,000 次。动态误差另固定原生相对 ADE 最优模式，比较修正前后同模式。输出敏感性在 ±X、±Y 四个方向分别施加 0.25、0.5、1 m。干预全为同权重离线代数运算。

## 预设开发筛选

H1 的 G−R 两个 seed EPA_macro 都须为正，平均至少 +0.005，每个 seed 两类 EPA 分别不得下降超过 0.005。S1 不能存在明确且未经解释的系统性反向结果。H1 的 G−A0 两个 seed EPA_macro 都须为正，报告 S1 方向及共同 GT 的支持性证据。G 的定位补偿应优于零补偿，比较 R 的语义与关闭各修正的作用，报告系统代价。仅在两项主要比较和机制证据均有支持时标记 GDC_HYPOTHESIS_SUPPORTED_ON_DEVELOPMENT，否则为 GDC_HYPOTHESIS_NOT_ESTABLISHED。开发筛选不等价于显著性检验。不追加调参、数据或训练。
