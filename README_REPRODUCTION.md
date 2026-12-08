# SparseDrive-S 单卡复现

官方起点为 `fbadea693cbef3f3daea7705e521c0dd3321605c`。本目录的 `reproduction/rtx5070ti` 分支提供 RTX 5070 Ti 上的单卡训练与评测入口。所有以下命令从本目录执行。宿主机需允许进程访问 NVIDIA 设备和单机 NCCL 的本地通信。

## 环境与输入

检查 `reproduction/logs/host_probe.log` 和本次报告。环境入口位于 `reproduction/install_environment.sh`，CUDA 扩展的本地构建与独立参考测试如下。

```bash
unset PYTHONPATH
SPARSEDRIVE_PYTHON=/home/ee615/anaconda3/envs/mid/bin/python bash reproduction/install_environment.sh
bash reproduction/build_sparse_ops.sh
PYTHONPATH="$PWD" .venv/bin/python -m reproduction.verify_operators
```

| 路径 | 内容 |
|---|---|
| `data/nuscenes-mini/` | 已有 mini 数据，展开后包含原始元数据、六相机、LiDAR、地图和 CAN 消息 |
| `data/nuscenes/` | 实际已有的完整 trainval 数据根目录，目录内有 `v1.0-trainval/`、`samples/`、`sweeps/`、`maps/`、`can_bus/` |
| `ckpt/sparsedrive_stage1.pth` | 官方 Stage 1 初始化 |
| `ckpt/sparsedrive_stage2.pth` | 官方 Stage 2 评测 |
| `ckpt/resnet50-19c8e357.pth` | 官方 quick start 指定的 R50 初始权重 |
| `data/kmeans_eval/` | 从 Stage 2 checkpoint 中恢复的模型构造用 arrays |
| `data/kmeans_smoke/` | Stage 1 det/map 和 Stage 2 固定 motion/plan arrays，仅供 mini 工程检查 |
| `data/kmeans/` | 正式训练 anchors，来自完整 train split 的官方 K-means |

数据准备命令只处理本地文件。它会先核查相机 keyframe、LiDAR keyframe 与 converter 引用的 sweeps、地图、CAN、标准场景划分，再使用官方 converter 生成 info 文件。

```bash
bash reproduction/prepare_data.sh mini
bash reproduction/prepare_data.sh trainval
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m reproduction.generate_anchors --seed 0 \
  2>&1 | tee reproduction/logs/kmeans_trainval.log
```

官方 weights 清单位于工作区 `reproduction_assets/`。保留发布 SHA256，与准备脚本一起传入，checkpoint 读路径优先尝试 `weights_only=True`。对来源已核实且文件 SHA256 匹配的发布件，允许仅为该文件使用旧格式兼容加载。

```bash
export STAGE1_SHA256=$(awk '$2 == "sparsedrive_stage1.pth" {print $1}' ../reproduction_assets/SHA256SUMS)
export STAGE2_SHA256=$(awk '$2 == "sparsedrive_stage2.pth" {print $1}' ../reproduction_assets/SHA256SUMS)
.venv/bin/python -m reproduction.checkpoints ckpt/sparsedrive_stage2.pth \
  --stage2-sha256 "$STAGE2_SHA256" \
  --stage1 ckpt/sparsedrive_stage1.pth --stage1-sha256 "$STAGE1_SHA256" \
  --output work_dirs/official_assets
ln -s ../work_dirs/official_assets/stage2_anchors data/kmeans_eval
ln -s ../work_dirs/official_assets/stage1_smoke_anchors data/kmeans_smoke
```

## 官方权重评测

首个命令使用真实 mini validation 的首个完整场景，输出逐帧预测。后两个命令分别使用各自完整的官方 validation split，保留 detection、tracking、map、motion 和 planning 五个评测路径。每次启动新进程，缓存从空状态开始。

```bash
bash reproduction/run_eval.sh mini ckpt/sparsedrive_stage2.pth "$STAGE2_SHA256" work_dirs/stage2_mini_scene scene
bash reproduction/run_eval.sh mini ckpt/sparsedrive_stage2.pth "$STAGE2_SHA256" work_dirs/stage2_mini_val
bash reproduction/run_eval.sh trainval ckpt/sparsedrive_stage2.pth "$STAGE2_SHA256" work_dirs/stage2_trainval
.venv/bin/python -m reproduction.summarize_metrics work_dirs/stage2_trainval --split trainval
```

已有预测可以在 CPU 上重复评测。下例使用已生成的 mini 验证集预测，读取 checkpoint 用于模型与参数核验。

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES= .venv/bin/python tools/test.py \
  projects/configs/sparsedrive_small_stage2_single_eval_mini.py ckpt/sparsedrive_stage2.pth \
  --launcher none --deterministic --strict-checkpoint --trusted-checkpoint-sha256 "$STAGE2_SHA256" \
  --result_file work_dirs/stage2_mini_val/predictions.pkl --eval bbox \
  --metrics-out work_dirs/stage2_mini_val/metrics.json --cfg-options work_dir=work_dirs/stage2_mini_val
.venv/bin/python -m reproduction.summarize_metrics work_dirs/stage2_mini_val --split mini
```

## Stage 1 初始化的单卡训练

mini 用于验证 AMP、运动损失的梯度、时序和恢复流程。正式训练使用完整 trainval 的训练集和正式训练 anchors。短跑通过后由 Stage 1 建立新的模型和训练状态，单卡 microbatch=1，累积 48，总计 281,280 个 microbatch、5,860 次名义更新。差别包括单个时序流、单卡 BatchNorm 统计、连续帧相关性和 AMP 动态缩放。

```bash
bash reproduction/run_train.sh mini-smoke work_dirs/train_mini_smoke
bash reproduction/run_train.sh mini-benchmark work_dirs/train_mini_benchmark
bash reproduction/run_train.sh smoke work_dirs/train_trainval_smoke
bash reproduction/run_train.sh benchmark work_dirs/train_trainval_benchmark
bash reproduction/run_train.sh formal work_dirs/train_stage2
```

使用相同模式和原运行目录续训，可为运行加新日志。AMP 累积窗口边界保存模型、优化器、缩放器、更新计数与主进程 RNG。续训从 sampler 的下一个序列组起点恢复，重新启动 worker、预取和流式缓存。日志记录丢弃的组尾样本数。

```bash
tail -n 50 work_dirs/train_stage2/train.log
find work_dirs/train_stage2 -maxdepth 1 -name 'iter_*.pth' -print
resume_checkpoint=$(find work_dirs/train_stage2 -maxdepth 1 -name 'iter_*.pth' | sort -V | tail -n 1)
test -f "$resume_checkpoint" && bash reproduction/run_train.sh formal work_dirs/train_stage2 "$resume_checkpoint"
```

用 `run_eval.sh trainval` 评测本机训练的最终 checkpoint。该脚本严格检查模型 state_dict，可在第 3 个参数传入该 checkpoint 的实际 SHA256。评测模型构造使用相同形状的 anchors，模型参数随后完整由本机 checkpoint 覆盖。最终的 car 和 pedestrian 指标分别出现在 `metrics.json` 和汇总表中。

本次已有的 mini 恢复与训练模型评测可按以下命令重复。

```bash
bash reproduction/run_train.sh mini-smoke work_dirs/train_mini_smoke_resume_repeat work_dirs/train_mini_smoke_retry/iter_25.pth
local_hash=$(cut -d' ' -f1 work_dirs/train_mini_benchmark/checkpoint.sha256)
bash reproduction/run_eval.sh mini work_dirs/train_mini_benchmark/iter_288.pth "$local_hash" work_dirs/local_mini_val_repeat
.venv/bin/python -m reproduction.summarize_metrics work_dirs/local_mini_val_repeat --split mini
```
