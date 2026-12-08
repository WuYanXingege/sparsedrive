# EB-PnP V2

V2 在固定 V1 提交 `b1d999a389111e0d4e7a168608fdd148ab392d5c` 上加入 ORBU。合法 anchor 的检索、额外几何和视觉证据、历史正确概率与实际反馈控制各自独立。MPBM、BCMD 和原始感知预测任务接口保留。 [架构与公式](architecture.md) · [V1 失效分析](v1_failure_analysis.md)

对照在 S1 开发划分上进行，使用同一官方 Stage 2 初始化、同一时序采样和 96 次有效 AdamW 更新。S1 共有 1,503 个训练帧及 765 个验证帧。额外风险约束使用同权重对照定位敏感性。 [训练与评价协议](training_protocol.md) · [独立留出集核查](holdout_inventory.json)

## 复跑与解释

- [工程验证](implementation_report.md) · [复跑命令](reproduction_commands.md)
- [解释边界](known_limitations.md) · [固定数据清单](../eb_pnp_v1/dataset_manifest.json)
