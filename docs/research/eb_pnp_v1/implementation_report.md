# EB-PnP v1 工程验收

上游 SparseDrive 固定到 `fbadea693cbef3f3daea7705e521c0dd3321605c`，Blackwell 工程基线位于 `1976a0fe797aa5a47212b3bd90103078f7039312`。EB-PnP 在该基线上添加 `EBPnPHead`、概率运动记忆、观测证据更新、概率运动解码及新增损失。原检测、地图、运动、规划、深度监督与模型梯度保持联通。各模块的输入、张量尺寸、公式和默认值见 [架构](architecture.md)。

| 改动路径 | 实际改动 |
| --- | --- |
| `projects/mmdet3d_plugin/models/belief/` | 记忆、软关联、拒绝、坐标更新、运动模式条件化及训练损失 |
| `models/detection3d/detection3d_head.py` | 最后一次 refine 前接入反馈，随后提交最终检测状态 |
| `models/motion/motion_planning_head.py` | 条件化原六路 motion queries，并为当前预测输出被监督的概率和方差 |
| `datasets/nuscenes_3d_dataset.py`、`projects/configs/sparsedrive_small_stage2.py` | 为时间流提供 scene 和 sample 标识 |
| `apis/mmdet_train.py`、`apis/single_gpu.py` | 单 rank 本地封装、严格初始化审计、实测梯度和参数变化 |
| `projects/configs/eb_pnp_v1/` | A–E 开发配置，共用采样、训练设置和初始权重 |
| `reproduction/`、`scripts/` | 可重跑验收、受控干预、子集准备、验证和指标输出 |

## 真实数据工程验收

- 同一 CUDA `grid_sample` 后端上，原 SparseDrive 和 A 在四个真实样本的检测分类、三维框、跟踪 ID、地图、运动、规划和原训练损失逐位一致。原模型自重复也逐位一致。首次使用原生 packed CUDA 聚合时，原模型与 A 比对出现浮点差异。随后单独复跑原模型，尚无历史的第一帧也观察到 `0.002399` 的检测 logit 差异。生产训练与评测继续使用原生 packed CUDA。 [基线路径记录](baseline_bypass_report.json)
- D 的四帧缓存测试中，有效历史模式数为 `0 → 372 → 546 → 0`，每帧最终检测状态写回一次。独立合成用例验证了静止目标、自车平移和旋转、六模式匀速插值、方差及无效历史屏蔽。 [时序记录](temporal_memory_report.json) · [合成测试实测](belief_memory_synthetic.json)
- 更改未来 GT 后，同一推理输入和历史上的 D 输出逐位一致。联合重排历史模式和相应证据后，轨迹最大绝对误差 `9.54e-7`。 [因果性记录](causality_report.json)
- 检测损失传到感知反馈，真实运动回归损失传到 BCMD 和当前帧检测 feature，belief、association、rejection、uncertainty 与 existence 损失传到对应新增头。D 短训后的 11 条路径均获得有限非零梯度。训练审计中 47 个新增张量均已更新。 [梯度记录](gradient_report.json)
- D 从官方 Stage 2 独立完成 96 个 microsteps、2 次 AdamW 更新、0 次 AMP 跳步。真实断点试验从 `iter_48.pth` 恢复后继续到第 96 步和第 2 次更新。恢复时边界对齐跳过旧时间组剩余 13 帧并重新建立缓存。 [训练和资源记录](resource_profile.json)

## 兼容性处理

首次 D 尝试使用 `find_unused_parameters=True` 配合旧版 ResNet reentrant 检查点，在首个反向传播中触发 DDP 对同一参数重复标记 ready 的错误。研发配置改用单 rank 本地模型封装，时序数据仍通过原有分布式 sampler 读取。修复后 A 与 D 均完成真实联合训练。

## 参数规模

| 变体 | 总可训练参数 | 新增可训练参数 |
| --- | ---: | ---: |
| A | 85,910,169 | 0 |
| B | 85,977,311 | 67,142 |
| C | 86,046,245 | 136,076 |
| D | 86,083,558 | 173,389 |
| E | 86,083,933 | 173,764 |

五组配置实例化后实测参数数量。E 与 D 相差 375 个参数，约为 D 新增参数的 0.22%。评测延迟和训练耗时独立实测，参数数量仅用于限定容量对照。

## S1 训练资源

| 变体 | 新增张量实际更新 | 峰值 allocated（MiB） | 实测峰值设备占用（MiB） | 帧/秒 |
| --- | ---: | ---: | ---: | ---: |
| A | — | 3,669.23 | 5,808.19 | 2.196 |
| B | 16 / 16 | 3,684.29 | 5,808.19 | 1.339 |
| C | 40 / 40 | 3,707.41 | 5,814.19 | 2.076 |
| D | 47 / 47 | 3,704.86 | 5,836.56 | 2.123 |
| E | 17 / 17 | 3,686.28 | 5,810.56 | 2.153 |

吞吐取第 12 步之后的训练窗口，包含 DataLoader 和检查点落盘。B 的训练窗口与其他组的 CPU 地图评分重叠，吞吐受主机资源争用影响。D 的训练约比 A 每帧多用 3.4% 墙钟时间。 [训练及资源明细](resource_profile.json)
