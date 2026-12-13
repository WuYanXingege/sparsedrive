# VCM-PnP V1 · 视觉对应与未来运动模式联合建模

**VISUAL_MOTION_COUPLING_NOT_ESTABLISHED**

检测状态形成前确实出现了非独立软分配。保留边缘并消除关联后，同帧采样变化很小，两个 H1 完整反事实流的 EPA_macro 反而略高。没有证据支持联合依赖在本轮预算下带来稳定增量价值。**相对官方 A0 的实际系统收益也未建立。**

[预注册提交](https://github.com/WuYanXingege/sparsedrive/commit/a93bc1f85a1dc088573649a8c45a1d325695c4aa) · [协议](training_protocol.md) · [架构与工作定位](architecture.md) · [数学定义](mathematical_formulation.md) · [限制](known_limitations.md)

## 结果与判据

每组在 T2 训练 20,160 微步，420 次有效更新，无 AMP 跳步，覆盖全部 100 场景和 49 录制。相同 seed 的样本、增强和边界记录一致。12 次终点评测和两次 J 同权重 H1 反事实共 14 次成功完整推理，分别原生评分。S1 为开发集，H1 为 previously evaluated holdout。两者均为官方 val 的小子集。

| 集 | seed | 官方 A0 | 本轮 A | I | J | Jcf | J−I | J−A | J−A0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | 0 | 0.396221 | 0.391450 | 0.391400 | 0.394657 | — | +0.003256 | +0.003207 | −0.001564 |
| S1 | 1 | 0.393292 | 0.391176 | 0.397652 | 0.399827 | — | +0.002174 | +0.008651 | +0.006534 |
| H1 | 0 | 0.467201 | 0.461539 | 0.461815 | 0.466628 | 0.468088 | +0.004812 | +0.005089 | −0.000574 |
| H1 | 1 | 0.465050 | 0.472804 | 0.464057 | 0.463494 | 0.464166 | −0.000563 | −0.009310 | −0.001556 |

表中为两类原生 EPA 的均值，差值按未舍入值计算。官方 A0 复用 [OME](../ome_pnp_v1/README.md) 同一权重的两条流，未新跑。运行目录 A0、A1 指本轮训练的 A_seed0、A_seed1。Jcf 只改读表。

- H1 J−I 均值 +0.002125，低于 +0.005，且仅一个 seed 为正。NDS 两次下降 0.001874、0.002544，均在限制内。seed 1 车辆 EPA 下降 0.005090，超过 0.005 限制。共同 GT 车辆误差方向不一致，行人 minADE 两次增加。S1 上的两个正差未在 H1 稳定出现。
- H1 J−A 方向翻转。相对 I，J 的 IDS 两次减少，预测碰撞率两次下降，AMOTA、地图与规划 L2 方向混合。相对官方 A0，J 的 AMOTA 和地图 mAP 两次上升，IDS 与预测碰撞两次减少，但 NDS、车辆 EPA 两次降低，规划 L2 两次上升。未达强基线判据。
- [逐项结果与录制级区间](seed_comparison.md) · [S1](metrics_s1.csv) · [H1](metrics_h1.csv) · [共同目标](paired_forecast_results.json) · [全量差值](deltas.json)

## 同权重机制核验

下表前五行均以 H1 中 J 有普通有效对应的查询为统计对象，局部变化为逐元素绝对差均值。

| 量 | seed 0 | seed 1 |
|---|---:|---:|
| 有效查询 / 选中 | 94,276 / 97,408 | 94,243 / 97,408 |
| MI，nat | 0.001491 | 0.000574 |
| 联合与外积 L1 | 0.03149 | 0.02065 |
| 局部偏移变化，mm/坐标 | 0.225 | 0.162 |
| 检测 / 运动增量变化 | 6.17e-7 / 5.18e-6 | 4.04e-7 / 3.95e-6 |
| 完整流 EPA_macro，J−Jcf | −0.001460 | −0.000673 |

J 的模式视觉状态相邻余弦相似度约 0.9993、0.9991。H1 完整未来匹配车中约 97.4%、行人中约 95.3%–95.8% 有可投影历史。广泛的几何支持没有转化为稳定的预测收益。完整流的后续状态会分化，只有同帧干预固定了全部边缘与输入。不能从小幅反向差断言关联有害。

[分层和机制统计](coupling_mechanism_results.json) · [反事实](counterfactual_results.json) · [类别与模式核验](mode_alignment.json)

## 工程与资源

原生可学习 32,650,468 个参数，冻结 53,491,897 个。I/J 各增加 386,703 个参数。终点 A 的 315 个参数张量与 I/J 各 357 个参数张量发生变化，另保存 6 个变化 buffer。六次全状态组合恢复哈希均一致。六组训练循环累计 12.99 小时。A 约 2.95–3.19 帧/s，I/J 约 2.38–2.42 帧/s。PyTorch 训练峰值分配约 2,563–2,636 MiB。S1、H1 各一次完整推理约 115–144 秒。六个终点约 2.21 GiB，原子滚动另需约 0.37 GiB。本轮 /home 实验目录合计约 6.5 GiB。

[工程短跑](engineering_report.json) · [白名单示例](whitelist.json) · [梯度](gradient_path_report.json) · [投影](visual_projection_audit.json) · [运输约束](transport_constraint_report.json) · [资源](resource_report.json) · [运行清单](experiment_manifest.json)

本地状态、日志和预测在 /home/ee615/vcm_pnp_v1，工作盘索引在 work_dirs/vcm_pnp_v1。复用原 .venv 与 packed CUDA。运行脚本从仓库根目录调用，原有成功记录会跳过。中断恢复沿用 state.pth，包含优化器、AMP、调度位置、随机状态、采样计划摘要和微步位置，计划由固定 seed 重建。不要将终点状态当作独立完整模型。

```bash
bash reproduction/vcm_suite.sh
bash reproduction/vcm_evaluate.sh
.venv/bin/python -m reproduction.vcm_report
.venv/bin/python -m reproduction.vcm_audit
```

本轮终止于 V1，未启动新训练、V2 或参数搜索。
