# SparseDrive-S 单卡复现进展

更新于 2026-12-08。单张 RTX 5070 Ti 已通过工程验证，包括官方 Stage 2 权重的 mini 验证集评测，以及从官方 Stage 1 初始化的 mini 和真实 trainval 子集联合训练。完整 trainval 评测与训练仍待其余传感器数据。

## 环境与代码版本

- 单张 NVIDIA RTX 5070 Ti 16 GB（`sm_120`），Ubuntu 20.04.6 LTS，驱动 570.133.07，CUDA Toolkit 12.8.93。
- Python 3.10.20、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、MMCV Full 1.7.1、MMDetection 2.28.2。
- 官方代码固定在 `fbadea693cbef3f3daea7705e521c0dd3321605c`，工程改动在本地提交 `1976a0fe797aa5a47212b3bd90103078f7039312`。已验证 `sm_120` CUDA 算子、PyTorch SDPA、单卡 DDP、AMP 累积与训练恢复。 [官方代码](https://github.com/swc-17/SparseDrive/commit/fbadea693cbef3f3daea7705e521c0dd3321605c) · [官方权重](https://github.com/swc-17/SparseDrive/releases/tag/v1.0)

## A 工程验证

官方 Stage 2 权重严格加载了 1,324 个张量。nuScenes mini 包含 323 个训练样本和 81 个验证样本，官方权重与本机训练权重均评测了全部 81 个验证样本。

| mini_val 指标 | 官方 Stage 2 权重 | 本机 Stage 1 初始化后 6 次更新 |
| --- | ---: | ---: |
| NDS | 0.4823 | 0.4815 |
| Detection mAP | 0.4282 | 0.4323 |
| AMOTA | 0.5680 | 0.6034 |
| 地图 mAP | 0.7741 | 0.5164 |
| car EPA | 0.6117 | 0.5718 |
| pedestrian EPA | 0.4911 | 0.2179 |
| 规划 L2 | 0.7552 m | 6.1654 m |

mini 基准从官方 Stage 1 初始化，完成 288 个微步和 6 次 AdamW 更新，无 AMP 跳步。50 个微步预热后，以 238 个样本测得 1.996 样本/秒，PyTorch 峰值分配为 3,995.91 MiB。48 步梯度累积的 checkpoint 恢复和继续更新也已通过。

### 真实 trainval 子集训练

下载官方 `v1.0-trainval06_keyframes.tgz` 和 `v1.0-trainval_meta.tgz`，归档合计 4,318,499,621 字节。选取官方训练划分中与 mini 无交集的 `scene-0535`、`scene-0566` 和 `scene-0584`，共 122 帧。官方转换器生成训练记录，核验了 854 个六相机与 LiDAR 关键帧文件及对应的 CAN 数据。保留历史帧元数据，当前管线读取关键帧 LiDAR 生成辅助深度监督。 [Motional 官方数据分发](https://registry.opendata.aws/motional-nuscenes/)

从官方 Stage 1 初始化，在检测、地图、运动预测和规划联合训练配置下运行 96 个微步。每 48 个微步更新一次，2 次 AdamW 更新均成功，AMP 跳步为 0。运动损失对检测特征产生非零梯度，3 次跨场景切换通过缓存检查。第 48 和第 96 步的 checkpoint 均能回读，抽查的骨干及各任务分支参数在两次保存之间均有更新。

## B 官方 Stage 2 权重完整评测

待提供完整 nuScenes trainval 的验证集传感器数据。当前的 trainval06 工程子集仅含训练场景，正式评测需要官方 `val` 的 6,019 帧。

## C Stage 1 初始化的完整单卡训练

待提供官方 `train` 的 28,130 帧所需传感器数据，并从训练划分生成正式 anchors。正式配置为单卡 microbatch=1、梯度累积 48、10 个名义 epoch，对应 281,280 个微步和 5,860 次计划更新。完成训练后再运行完整验证集评测。
