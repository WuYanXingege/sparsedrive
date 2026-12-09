# SparseDrive-S 当前与未来的联合细化

**正式实验进行中。** 本轮在 S1 上比较同容量的 J_bi 与 J_uni，并独立比较 J_bi 与同预算原始 A。四项工程检查已经通过。六组正式模型的训练顺序、每组 18,432 步、终点评分和开发筛选阈值已在 `69b1c444acd599b4a7c94a1812ab8cd855e130c8` 固定。 [训练协议](training_protocol.md) · [架构与已有工作](architecture.md)

在 3 个真实帧上，两种零投影模型和 A 的原生主输出、各原始任务损失与统一后端的 SparseDrive 基线逐位一致，跨场景时序调用与重置一致。两种 J 各有 396,288 个可训练新增参数。J_bi 的 192 步工程短跑完成 4 次更新，AMP 跳步为零。MMCV 检查点会写出布尔掩码；将其显式注册为持久缓冲区后，原工程检查点的全部 1,352 个张量与 AdamW 状态严格重载成功。该修正不改变掩码值或训练计算。 [工程实测](engineering_report.json)

独立场景状态为 `INDEPENDENT_HOLDOUT_NOT_AVAILABLE`。S1 之外有完整关键帧的 37 个本地场景中，10 个属于已用于开发的 mini，另 27 个与 S1 属于同一录制。 [额外场景逐项清单](holdout_inventory.json) · [资源实测](hardware_start.json) · [解释范围](known_limitations.md)
