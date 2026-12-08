# RTX 5070 Ti 单卡 SparseDrive-S 复现记录

执行日期为 2026-12-08（Asia/Shanghai）。官方仓库起点是 `fbadea693cbef3f3daea7705e521c0dd3321605c`，独立分支为 `reproduction/rtx5070ti`。 [固定提交](https://github.com/swc-17/SparseDrive/commit/fbadea693cbef3f3daea7705e521c0dd3321605c)

## 实测环境

| 项目 | 实测 |
|---|---|
| 系统 | Ubuntu 20.04.6 LTS，Linux 5.15.0-139-generic，主机虚拟化检测返回 `none` |
| CPU / 主内存 | Core i9-10900K，10 核 20 线程，31 GiB RAM，15 GiB swap |
| GPU | 单张 NVIDIA RTX 5070 Ti，SM 12.0，16,303 MiB 显存，初次宿主机探测可用 15,104 MiB |
| NVIDIA 驱动 | 570.133.07，GPU 和单机 NCCL 通过宿主执行实测 |
| 编译工具链 | CUDA Toolkit 12.8.93，GCC/G++ 9.4.0，Ninja 1.11.1 |
| Python 和框架 | Python 3.10.20，PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128，MMCV Full 1.7.1，MMDetection 2.28.2，nuScenes devkit 1.1.10 |
| 磁盘初测 | 工作区 NTFS 数据盘 301 GiB 总计、113 GiB 可用，`/tmp` 所在 ext4 9.4 GiB 可用 |

默认执行沙箱屏蔽 `/dev/nvidia*`，经授权的宿主执行具备 CUDA 设备访问能力。Python 3.10 与 PyTorch 2.8.0 cu128 已在本机存在并实测支持 `sm_120`，因此采用该组合。早期 converter、官方权重实测和 50 步检查使用本机 Python/Torch 加临时项目依赖层。独立 `.venv` 随后安装完成并通过 `pip check`、项目导入、DDP、TensorBoard 和 MOT accumulator 检查。构建和实际版本分别记录在安装脚本、独立环境锁和临时依赖层版本日志中。 [安装脚本](reproduction/install_environment.sh) · [环境锁](reproduction/requirements-cu128.lock) · [临时依赖层版本](reproduction/logs/overlay_runtime_versions.log) · [PyTorch 官方版本组合](https://pytorch.org/get-started/previous-versions/#v280) · [NVIDIA 计算能力表](https://developer.nvidia.com/cuda/gpus)

## A. 工程运行验证

- CUDA 张量前向和反向、MMCV sigmoid focal loss、单 rank DDP 的 DataContainer CUDA scatter、DDP 前向和训练反向均通过。focal loss 对独立实现前向与梯度最大绝对误差分别为 `2.24e-8`、`2.98e-8`。 [CUDA/MMCV 日志](logs/environment-canonical-ddp.log)
- SparseDrive deformable aggregation 在独立 `.venv` 内以 `sm_120` 重新构建，前向与三个输入梯度对照通过。独立参考使用 PyTorch `grid_sample` 和原分组权重求和，前向最大绝对误差 `3.58e-7`。 [构建日志](reproduction/logs/build_deformable_aggregation.log) · [算子日志](reproduction/logs/verified_operators_rebuild.log)
- 注意力替换为 PyTorch SDPA，保留原投影参数、残差、位置编码、dropout、scale 和 mask。实测自注意力、交叉注意力、布尔 keep mask 和带 padding 的右下对齐 causal mask 的前向及梯度。FP32 最大前向绝对误差 `2.38e-7`，FP16 AMP 为 `4.50e-4`。参考为独立的矩阵乘法与 softmax 实现，旧 FlashAttention CUDA 内核未运行。 [算子日志](reproduction/logs/verified_operators_rebuild.log)
- 独立 AMP 测试实测了累积、尾部窗口归一化、梯度裁剪、人工触发的 overflow、跳步期间保持 LR、以及优化器、缩放器、计数和 RNG 恢复。 [AMP 对照日志](reproduction/logs/verified_amp_final_env.log)
- 官方 Stage 2 模型严格加载 1,324 个张量，缺失、额外键、尺寸差异均为空，四个构造 anchors 与完整加载后的模型张量逐值相同。 [加载日志](work_dirs/official_assets/model_build.log)
- mini 审计通过。8 个训练场景 323 帧，2 个验证场景 81 帧。七路传感器各核对 404 个关键帧文件，并核对 3,900 条 LiDAR 历史路径、map expansion 和 CAN，converter 无过滤场景。数据来自已有本地压缩包，下载范围限于官方权重、发布日志和 mini 所需的地图与 CAN 元数据。 [mini 审计](../reproduction_assets/nuscenes-mini-data-audit.json) · [converter 日志](work_dirs/data_mini/converter.log)
- `scene-0103` 的 40 帧完整场景推理生成 40 条预测。模型保持 batch=1 的时序采样，在新的进程中运行。推理进度记录约 17 秒，包含首批初始化与数据读取。 [真实场景日志](work_dirs/stage2_mini_scene/eval.log)
- 从官方 Stage 1 初始化的 mini 联合训练检查完成 50 个 microbatch、50 次成功 AdamW 更新。第 1 个有有效监督的样本仅对运动回归损失反传，当前帧检测特征与最后一个检测 LayerNorm 权重的梯度范数分别为 `0.0466408`、`0.0863451`。47 个连续间隔与两次跨场景切换通过检查，跨场景的 ego 历史队列长度回到 1。 [联合训练日志](work_dirs/train_mini_smoke_retry/train.log)
- 恢复 `iter_25.pth` 后继续完成第 26–50 步。第 26 步沿用原调度位置，LR 为检测头等参数组 `1.5015e-4`、骨干 `1.5015e-5`。恢复时在新进程从下一个序列组开始，跳过 16 个组尾样本，重新建立 worker 及流式缓存。 [真实恢复日志](work_dirs/train_mini_smoke_resume/resume-20261208T051046Z.log)
- `.venv` 的重新初始化 mini 基准完成 288 个 microbatch，48、96、144、192、240、288 步共成功执行 6 次 AdamW 更新，AMP scale 为 1,536，跳步为 0。最终 checkpoint 内有 AMP、RNG、1,148 个优化器参数状态和 1,324 个模型张量。与官方 Stage 1 比较，ResNet 骨干、FPN、深度监督、检测和地图分支的参数均有更新。该次启动继承了 ROS/AB3DMOT 搜索路径，实际训练的 Torch、Torchvision、MMCV、MMDetection、NumPy、devkit 与 TensorBoard 均解析到 `.venv`。 [基准日志](work_dirs/train_mini_benchmark/train.log) · [参数和依赖核对](work_dirs/train_mini_benchmark/training_evidence.json) · [SHA256](work_dirs/train_mini_benchmark/checkpoint.sha256)
- 官方权重完成 `mini_val` 全部 81 帧的五项评测。NDS `0.4823`，AMOTA `0.5680`，地图 mAP `0.7741`，规划 L2 `0.7552 m`。car 的 EPA、minADE、minFDE、MissRate 分别为 `0.6117`、`0.3383 m`、`0.4652 m`、`0.0535`。pedestrian 分别为 `0.4911`、`0.7298 m`、`1.0753 m`、`0.1472`。该 split 的数值仅用于工程运行验证。 [81 帧指标表](work_dirs/stage2_mini_val/metrics.md) · [评测日志](work_dirs/stage2_mini_val/eval_replay.log)
- 本机训练的 `iter_288.pth` 用同一 mini split 独立完成 81 帧的推理和五项评测。该工程 checkpoint 只有 6 次更新。 [本机 checkpoint](work_dirs/train_mini_benchmark/iter_288.pth) · [本机指标表](work_dirs/local_mini_val/metrics.md) · [本机评测日志](work_dirs/local_mini_val/eval.log)

| mini_val 指标 | 官方 Stage 2 权重 | 本机 Stage 1 初始化、6 次联合更新 |
|---|---:|---:|
| NDS | 0.4823 | 0.4815 |
| Detection mAP | 0.4282 | 0.4323 |
| AMOTA | 0.5680 | 0.6034 |
| 地图 mAP | 0.7741 | 0.5164 |
| car EPA / minADE / minFDE / MissRate | 0.6117 / 0.3383 m / 0.4652 m / 0.0535 | 0.5718 / 0.9149 m / 1.4423 m / 0.0781 |
| pedestrian EPA / minADE / minFDE / MissRate | 0.4911 / 0.7298 m / 1.0753 m / 0.1472 | 0.2179 / 2.1910 m / 3.8845 m / 0.5909 |
| 规划 L2 | 0.7552 m | 6.1654 m |
| 规划 box collision rate | 0.242% | 0.845% |

基准在 50 个预热 microbatch 后计时。238 个样本耗时 `119.218 s`，吞吐量 `1.996 样本/s`，其中数据等待 `15.497 s`，两次 checkpoint 写入共 `8.800 s`。PyTorch 分配峰值 `3,995.91 MiB`，保留峰值 `4,766.00 MiB`，采样到的 GPU 总占用最高 `6,211.19 MiB`，训练主进程峰值 RSS `4,823.26 MiB`。将同一速率外推至 281,280 个 microbatch，训练循环约 `39.1 h`，含 mini 的读取和保存频率。按实测分项外推，扣除数据等待和 checkpoint 写入后约 `31.2 h`，数据等待约 `5.1 h`。正式数据盘吞吐和完整验证时间未实测。 [吞吐与显存日志](work_dirs/train_mini_benchmark/train.log)

## B. 官方 Stage 2 权重的完整 validation

**未完成。** 官方权重的 trainval 入口实测因缺少 `data/nuscenes/v1.0-trainval/scene.json` 在预检阶段停止，本地目录盘点仅发现实际可用的 mini。完整验证集本机实测值与差值留空。 [评测预检](work_dirs/stage2_trainval/data_audit.json) · [本地资源搜索](../reproduction_assets/resource-search.log)

| 指标 | 官方 Stage 2 trainval 参考 | 本机完整 validation | 差值 |
|---|---:|---:|---:|
| NDS | 0.5257 | — | — |
| AMOTA | 0.372 | — | — |
| car EPA | 0.492 | — | — |
| car minADE (m) | 0.61 | — | — |
| car minFDE (m) | 0.95 | — | — |
| car MissRate | 0.133 | — | — |
| pedestrian EPA | 0.4074 | — | — |
| pedestrian minADE (m) | 0.7208 | — | — |
| pedestrian minFDE (m) | 1.0624 | — | — |
| pedestrian MissRate | 0.1442 | — | — |

NDS、AMOTA 和 car 使用官方 README 的发布权重表数值，pedestrian 使用配套日志末尾 `test with tracking` 的独立行。 [README 发布值](https://github.com/swc-17/SparseDrive/blob/fbadea693cbef3f3daea7705e521c0dd3321605c/README.md#main-results-1) · [Stage 2 发布日志](../reproduction_assets/sparsedrive_stage2_log.txt#L2526)

## C. Stage 1 初始化的完整单卡 Stage 2 训练

**未完成。** 正式训练入口的实际预检因缺少完整训练数据停止，四类正式 anchors 需由官方 train split 生成。正式配置保持 R50、256×704、联合任务与监督、官方时序 sampler 和数据增强。由每名义 epoch 586 次更新、共 10 个名义 epoch 推导，单卡 microbatch=1、累积 48 对应 281,280 个 microbatch 和 5,860 次名义更新。500 次成功更新的 warmup 对应无 overflow 时的 24,000 个 microbatch。单卡时序流、BN 统计、连续帧相关性和动态 AMP 行为与官方八卡训练存在差异。 [正式训练预检](work_dirs/train_stage2/data_audit.json)

官方 Stage 1 为 1,179 个张量。Stage 2 新增 145 个运动预测及规划键，其他共有键尺寸和 dtype 一致。工程训练检查从 Stage 1 的实际 det/map anchors 构造模型，剩余两种 anchors 取自 Stage 2 中 `requires_grad=False` 的固定 motion 和 plan 参数。正式训练配置使用单独的 `data/kmeans/`。 [权重差异](../reproduction_assets/stage1-to-stage2-keys.json) · [工程训练 anchors](work_dirs/official_assets/stage1_smoke_anchors/manifest.json)

## 源码兼容性及产物

| 范围 | 修改 |
|---|---|
| MMCV Full 1.7.1 | C++17、PyTorch CUDA 原子头文件路径、DDP forward 私有属性和 CUDA scatter 设备参数 |
| SparseDrive 模型 | FlashAttention 运算后端替换为 SDPA，checkpoint 的原参数名和维度保持一致 |
| 数据与评测 | 完整性审计、trainval 跳过 test converter、mini 拆分配置、评测严格权重核对、跟踪绘图关闭、CPU 重放预测、输出 JSON 及解析配置 |
| 旧格式兼容性 | motmetrics 1.1.3 的 `Iterable` 导入改为 `collections.abc`。官方 R50 旧格式权重经固定 SHA256 核验后重新封装，逐一验证 267 个张量完整一致 |
| 单卡训练 | 在原 MMCV 训练入口接入 AMP 梯度累积、按成功更新计数的 LR、AMP/优化器/RNG checkpoint 恢复、时序与运动梯度诊断 |

安装、构建、训练和恢复命令见 [运行说明](README_REPRODUCTION.md)。本次下载的官方 Stage 1、Stage 2、ResNet-50 和日志的 URL、尺寸、SHA256 见 [资产清单](../reproduction_assets/asset-manifest.json)。官方模型加载的逐张量内容见 [Stage 1](work_dirs/official_assets/stage1_state.json) 和 [Stage 2](work_dirs/official_assets/stage2_state.json)。
