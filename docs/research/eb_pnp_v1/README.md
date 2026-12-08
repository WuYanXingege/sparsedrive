# EB-PnP v1 实验记录

EB-PnP 在 SparseDrive-S 的最后检测细化前更新多模态运动记忆。更新后的状态作用于当前检测和下一轮预测。原有检测、地图、运动、规划和深度监督共同训练。代码基于官方 SparseDrive 的固定提交 `fbadea693cbef3f3daea7705e521c0dd3321605c` 和 RTX 5070 Ti 适配基线 `1976a0f`。

## 已验证结果

| 状态 | 实测依据 |
| --- | --- |
| `IMPLEMENTATION_PASS` | MPBM、EBAU、BCMD 和 A–E 配置已接入，原模型路径可独立启用。 |
| `ENGINEERING_VALIDATION_PASS` | 统一 `grid_sample` 后端上的 A 路径逐位一致，真实数据梯度、时序缓存、未来 GT 独立性与断点恢复通过。生产 CUDA 扩展的初次对照差异保留在工程记录中。 |
| `SHORT_TRAINING_PASS` | D 实际训练 96 个 microsteps，2 次有效 AdamW 更新，0 次 AMP 跳步，47 个新增参数张量发生变化。 |
| `DEVELOPMENT_SUBSET_RESULTS` | S0 的 A、D 在固定 122 帧上同预算训练，并完整评测 `mini_val` 的 81 帧。 |
| `MECHANISM_EVIDENCE_AVAILABLE` | S0 完成 17 个 81 帧受控条件，独立记录几何错位、缺失、身份和模式干预。 |
| `FULL_TRAINING_COMPLETED`、`FULL_BENCHMARK_VALIDATED` | 待完整 nuScenes trainval 数据。 |

## S0 同预算联合微调

所有模型从官方 Stage 2 初始化。表中数据经过原 SparseDrive 评测器计算。

| 版本 | NDS | 检测 mAP | AMOTA | 车辆 EPA | 行人 EPA | 地图 mAP | 规划 L2（m） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原始模型 | 0.4754 | 0.4189 | 0.5636 | 0.5642 | 0.5234 | 0.7597 | 0.8972 |
| D 完整 EB-PnP | 0.4808 | 0.4276 | 0.5628 | 0.5724 | 0.5276 | 0.7567 | 0.8797 |

当前仅有两段验证序列和单个随机种子，差值的泛化和误差传播机制仍需扩大样本检验。逐项指标和 SHA256 见 [mini_results.csv](mini_results.csv)。

## S0 受控机制

在 A、D 共同匹配的 1,413 个目标上，A 与 D 的条件 minADE 分别为 0.8292 m、0.8305 m。两组全部匹配数为 1,435、1,438，符合 12 步未来条件的目标共 1,845 个。

| D 条件 | 配对共同目标 | 平均历史质量 | 平均候选可靠度 | 错误历史接受率 |
| --- | ---: | ---: | ---: | ---: |
| 无干预，与 A 配对 | 1,413 | 0.2208 | 0.3094 | 0.0830 |
| 仅新增记忆的全部模式平移 6 m，与干净 D 配对 | 1,430 | 0.0611 | 0.0855 | 0.0114 |
| 禁用 EBAU 当前证据，与干净 D 配对 | 1,431 | 0.3591 | 0.4983 | 0.3031 |

6 m 冲突下历史质量和错误接受率下降，同时候选召回由 0.9810 降至 0.6721，反映检索和更新的共同作用。证据缺失时保留了更多历史，错误接受率也上升。干净 D 中通过诊断标签判为正确的历史仍有约 58% 落在拒绝阈值以下。同样给原生共享缓存 anchor 加 2 m 偏移，A 和 D 的车辆 EPA 分别为 0.2716 和 0.2703，两组均明显退化。 [机制结果 CSV](mechanism_results.csv) · [条件及样本清单](mechanism_results.json)

## 追溯

- [架构与数学定义](architecture.md) · [工程验收](implementation_report.md) · [局限](known_limitations.md)
- [数据和存储审计](dataset_storage_report.md) · [数据清单](dataset_manifest.json) · [相关工作边界](novelty_boundary.md)
- [训练协议](training_protocol.md) · [执行命令](reproduction_commands.md) · [实验清单](experiment_manifest.json) · [资源与训练记录](resource_profile.json)
