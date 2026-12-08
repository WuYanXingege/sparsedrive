# EB-PnP V3：反事实任务效用反馈

本研究在 SparseDrive-S 最后一层检测细化上，用无反馈和完整候选反馈对同一 query 与 GT 的任务损失差训练效用头。F 始终采纳完整候选，G 学习是否采纳。性能对照范围为 S1 的 1,503 个训练帧及 765 个开发验证帧。 [架构](architecture.md) · [局部任务效用定义](task_utility_definition.md) · [固定训练协议](training_protocol.md)

## 工程验证

RTX 5070 Ti 上的 G 工程短跑完成 144 步、3 次有效更新，AMP 跳步为零。效用头全部四个参数张量均有采样梯度和实际变化，最后一层权重最大绝对变化为 0.00030038。短跑含检查点 I/O 的吞吐为 1.997 帧／秒，PyTorch 峰值 allocated 为 3,745.21 MiB。正式训练从官方权重重新开始。 [梯度与参数实测](engineering/g_preflight.json)

在两个预先指定的训练场景各取 8 帧，第一帧重建历史。第一个场景的 5,177 个可评价查询有 154 个有益、615 个有害、4,408 个近零，第二个场景的 4,746 个查询分别为 25、46、4,675 个。两个方向都可复测，且两个场景都超过预先固定的 1% 非近零门槛。相同候选的教师标签重复计算逐位一致。以相同输出作为两条分支时 U 精确为零。每帧实测只调用一次 backbone、一次 InstanceBank 缓存、一次身份分配和一次 MPBM 写入。 [训练场景真实探针](engineering/signal.json)

统一 grid_sample 后端上，原始 A 的推理及训练损失均与原始 SparseDrive 逐位一致。G 改写未来 GT 的推理输出逐位一致。另一次检查从学生输入移除当前检测 GT 和未来轨迹标注，保留原生规划路线指令，顺利完成 16 帧推理。CPU 上使用实际 refinement 和损失模块，逐查询分子按原规则汇总后与原损失相差 3.87×10⁻⁷。 [A 与真实帧检查](engineering/bypass.json) · [原生损失一致性](engineering/local_teacher_cpu.json) · [梯度路径检查](engineering/ctuf_routing.json)

## 正式实验

Seed 0 的 F、G 均完成 4,608 步及 96 次有效更新，并在全部 765 个 S1 开发验证帧上评分。G−F 的 NDS 为 −0.02630，AMOTA 为 +0.01347，车辆 EPA 为 −0.00188，行人 EPA 为 +0.00780。 [F 的原始评分](seed0/official_metrics_f.json) · [G 的原始评分](seed0/official_metrics_g.json)

在相同 152 帧的干净回放中，G 对明显有益和有害反馈的平均控制强度分别是 0.49514 和 0.49546。缺证据加 6 m 错误历史时，对 1,351 个共同 GT 比较扰动引起的轨迹误差增量，G−F 的 minADE 差为 +0.00821 m，场景级 95% 区间为 [−0.00882, +0.02816] m。第二个 seed 已按同一协议开始独立训练。 [Seed 0 配对回放](seed0/mechanism_pairs.json)
