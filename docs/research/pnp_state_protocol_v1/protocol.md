# S1 冻结参数评测协议

源提交为 `502b12afc7dc34e81dc34eb9b9db540c98ea89ab`。本轮所有数据均来自冻结的 S1 开发验证集。19 个场景、765 帧按已归档的 sample token 序列输入，SHA256 为 `7c86a5f810337452e8bfcf4dda48cf3716a301d7d90a4b4d4337fa9544b82aff`。三份 checkpoint 的路径、大小、哈希与历史推理种子取自上一轮实验清单。五组都保留 A 的模型、图像预处理、四份 anchor、原生 packed CUDA、六模态十二步轨迹和原生评分器。 [上一轮清单](../pnp_result_diagnosis_v1/experiment_manifest.json)

## 两种时序协议

旧的 `legacy` 路径由网络自行处理时间间隔。在检测和地图的实例库中，2 秒掩码控制历史实例注入，非空缓存仍可送入时序注意力。本轮直接引用 A0 和两个 A_384 的三份旧评分。

新的 `scene_reset` 路径仅用于单进程、单 GPU、batch=1 的顺序评测。每帧读取模型实际收到的 sample token，通过冻结的 dataset.data_infos 找到 scene token，并与输入 metadata 中提供的场景身份核对。第一帧或前后 scene token 不同时，在模型 forward 前执行以下操作。

- 对 `head.det_head.instance_bank` 与 `head.map_head.instance_bank` 分别调用原生 `reset()`，清除缓存特征、anchor、身份、置信度和上一帧 metadata。
- 对 `head.motion_plan_head.instance_queue` 调用原生 `reset()`，同时清空目标和自车的特征、anchor 队列、历史身份、状态和有效期。
- 对检测和地图解码器实际带有 `dn_metas` 的 sampler 清除此临时时序状态。当前评测全程使用 eval 模式。
- 逐组件检查原生空历史字段。场景内后续帧自然继承缓存。边界计数依据输入身份，单列第一帧和后续场景切换。完整运行的边界记录见状态审计。

真实边界检查从 A0 的第一个完整场景开始。保留时序缓存快照以及 Python、NumPy、PyTorch CPU 和 CUDA 的 RNG 状态，在同一边界输入回放 legacy 和 scene_reset，并检查新场景下一帧。检查直接观察检测/地图时序注意力的历史 K/V、运动/规划队列、输出形状与有限性，以及模型持久张量哈希。原生 CUDA 存在数值非确定性，检查判据为实际缓存路径。 [边界实现](../../../reproduction/pnp_state_scene.py) · [真实帧检查](../../../reproduction/pnp_state_probe.py) · [状态审计](state_intervention_audit.json)

## BN 运行统计干预

每组均使用独立模型进程、eval、no_grad。每个 BN0 组先用正常流程严格加载相应 A_384 权重，在完成 AMP 及运行时设备、dtype 设置后，通过 `named_modules()` 查找实际的 PyTorch BatchNorm 子类，只向已注册的 `running_mean`、`running_var`、`num_batches_tracked` 写入同名官方张量的值。源 checkpoint 通过 SHA256 和模型键、形状检查，逐键核验转换后的复制值，官方源只读。全部可学习参数（含 BN affine）及非目标缓冲区分别在替换前后计算名称、dtype、形状和原始字节联合哈希。推理结束后再次核验已恢复的运行统计。未创建优化器或新的 checkpoint，也没有以数据重新估计 BN 统计。

`num_batches_tracked` 用于记录状态来源，常规 eval 的归一化使用运行均值与方差。BN0 结果仅检验训练后固定参数时替换缓冲区的效果，无法辨认训练阶段微批 BN 对梯度和权重的影响。官方运行统计可能与微调后的卷积及 BN affine 参数不匹配。 [BN 实现](../../../reproduction/pnp_state_bn.py) · [模块、白名单与逐键来源](state_intervention_audit.json)

## 固定矩阵

| 新运行 | 参数 checkpoint | 推理 RNG | 时序协议 | BN 运行统计 |
|---|---|---:|---|---|
| A0_SCENE | 官方 Stage 2 | 0 | scene_reset | 官方原有 |
| A384_S0_SCENE | A_384 seed 0 | 0 | scene_reset | seed 0 原有 |
| A384_S1_SCENE | A_384 seed 1 | 1 | scene_reset | seed 1 原有 |
| A384_S0_SCENE_BN0 | A_384 seed 0 | 0 | scene_reset | 官方 |
| A384_S1_SCENE_BN0 | A_384 seed 1 | 1 | scene_reset | 官方 |

A0 是共享的单一官方参照。五组每次只运行一个 GPU 推理进程。原生评分在 CPU 上回读已校验的预测，完整保留检测、跟踪、预测、地图与规划指标。评分分支直接使用内存中的预测对象或各任务自己的提交格式。本轮关闭该函数开头可选的原始列表重复序列化，保留各任务实际读取的格式化文件。 [评测配置](../../../projects/configs/pnp_state_protocol/scene.py) · [BN0 配置](../../../projects/configs/pnp_state_protocol/scene_bn0.py)

## 分析与执行

原生指标只比较同权重的 scene_reset 减 legacy、同 seed 的 BN0 减原有 BN、两种适配状态各自减 A0_SCENE。NDS、AMOTA 等指标按整个 S1 聚合。共同 GT 对每个 seed 分别计算 SCENE 与 A0、BN0 与 SCENE、BN0 与 A0 的直接交集。各模型独立匹配同类解码分数 ≥0.2、当前 LiDAR XY 距离 ≤2 m 的目标，GT 须有完整十二步未来。固定 sample token 和标注行，minADE 与 minFDE 分别独立在六个模态取最小值。按场景进行 2,000 次配对重采样，RNG seed 为 0，保留目标加权均值。误差差值为前者减后者，单位为米。每行区间以该组有贡献的场景为单位，范围限于固定权重、固定匹配；同一录制中的场景可能相关。 [原生差值](metric_deltas.csv) · [逐类配对](paired_forecast_results.json)

在已具备项目环境、权重与 S1 资产的仓库根目录运行。默认入口复用已完成且通过检查的阶段；空运行目录会先执行一次边界检查，再顺序完成五组 GPU 推理并交给原生评分。

```bash
.venv/bin/python -m reproduction.run_pnp_state_protocol --stage suite
.venv/bin/python -m reproduction.run_pnp_state_protocol --stage analysis
```

分阶段入口可用五组名称之一指定一份模型，下面以 seed 0 的 BN0 为例。首个命令需要已通过真实边界检查。

```bash
.venv/bin/python -m reproduction.run_pnp_state_protocol --stage inference --run A384_S0_SCENE_BN0
.venv/bin/python -m reproduction.run_pnp_state_protocol --stage evaluation --run A384_S0_SCENE_BN0
```

每组日志保存在 `work_dirs/pnp_state_protocol_v1/<组名>/{inference,evaluation}/eval.log`。命令、实际耗时、配置、权重与产物哈希登记于实验清单。 [实验清单](experiment_manifest.json) · [资源记录](resource_report.json)
