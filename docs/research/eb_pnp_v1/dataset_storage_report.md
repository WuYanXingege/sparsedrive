# nuScenes 数据与存储审计

本报告记录 2026-12-08 本机核查。S0 可供工程训练。S1 已完成缓存分片提取、转换和数据验收，覆盖 37 个官方 train 场景和 19 个官方 val 场景，共 2,268 帧。S2 完整验证与 S3 完整训练仍缺其余传感器关键帧。场景、样本令牌、路径和已核验的哈希见 [数据清单](dataset_manifest.json)。S0 与 S1 的评测结果使用 `DEVELOPMENT_SUBSET_RESULTS`。

## 实测资源

| 项目 | 核查结果 |
| --- | --- |
| CPU、内存、系统 | Intel Core i9-10900K，10 核 20 线程。Ubuntu 20.04.6，内核 `5.15.0-139-generic`。`free -h` 显示物理内存 31 GiB，核查时可用约 25 GiB，交换分区 15 GiB。 |
| GPU | 单张 RTX 5070 Ti，计算能力 12.0，驱动 `570.133.07`。`nvidia-smi` 读数为 16,303 MiB，检查时约 15,166 MiB 可用，GPU 算力进程为空。 |
| 工作区 | `/dev/sdb1`，NTFS/fuseblk，约 301 GiB 容量。S1 提取前可用约 87 GiB，提取后一次测量为 89,732,915,200 B（83.57 GiB），后续并行训练产出期间再次测得 84,417,896,448 B（78.62 GiB）。剩余 inode 约 9,125 万。 |
| 其他挂载点 | `/tmp` 与系统根分区同盘，展开官方元数据后约 5.0 GiB 可用。`/home` 可用约 163 GiB，当前工作区写权限不覆盖该挂载点。另一 ext4 数据分区 `/dev/sdb2` 约 3.2 GiB 可用。 |
| 已有数据与归档 | mini 占约 4,159,050,240 B。旧 trainval 工程资产目录共约 4,326,293,504 B，含 `trainval06` 关键帧归档 3,856,821,591 B、官方 trainval 元数据归档 461,678,030 B，以及已解压的 S0。 |
| 权重与训练产物 | 官方 Stage 1 为 907,903,010 B，Stage 2 为 1,033,678,905 B，原始 ResNet-50 骨干权重为 102,502,400 B。已有 `work_dirs` 在核查时约 8,441,157,120 B，其中八份带训练状态的检查点各约 1.034 GB。 |
| 环境与缓存 | 工作区 `.venv` 核查时占约 7,790,104,064 B。`/home` 的 Conda `envs` 与 `pkgs` 分别约 75,623,256,064 B、40,387,756,032 B，pip 缓存约 43,087,273,984 B。这些目录可有硬链接，分别以 `du` 核查的数字不能相加作为独立占用。 |

此前提到的 80 GB 与本机工作区的可用磁盘数量级一致。检查时使用 `df -h`、`df -i`、`lsblk`、`free -h`、`nvidia-smi` 和定向 `du -sB1`。剩余空间会随训练产物变化。

五组扩展子集训练和评分完成后，工作卷实测剩余 70,215,098,368 B（65.39 GiB）。开发实验目录约 19 GiB，S1 资产目录约 3.4 GiB。当前余量低于本报告对 S3 的 79.0 GiB 逐包峰值预算，也仍缺完整验证和训练所需的传感器数据。

## S0 与 S1 固定划分

| 入口 | 场景和帧数 | 数据版本和来源 |
| --- | ---: | --- |
| S0 训练 | 3 场景，122 帧 | `v1.0-trainval` 官方 train 的 `scene-0535`（41）、`scene-0566`（41）、`scene-0584`（40），复用原有 `trainval06` 提取。 |
| S0 验证 | 2 场景，81 帧 | `v1.0-mini` 的 `mini_val`，`scene-0103`（40）和 `scene-0916`（41），两场景同时属于完整官方 val。 |
| S1 训练 | 37 场景，1,503 帧 | `v1.0-trainval` 官方 train，含 S0 的三个训练场景，与官方 val 场景无交集。 |
| S1 验证 | 19 场景，765 帧 | `v1.0-trainval` 官方 val，与 S1 train 和所有 mini 场景无交集。 |
| S2 目标 | 150 场景，6,019 帧 | 完整官方 val，现有元数据完整，传感器文件覆盖仍不足。 |
| S3 目标 | 850 场景，34,149 帧 | 官方 train 有 700 场景、28,130 帧，官方 val 有 150 场景、6,019 帧。 |

S0 训练已核验 854 个关键帧文件、122 帧 CAN 状态，以及 119 帧有效 agent future 和 119 帧有效 ego future。`mini_train` 中的 `scene-0553`（41 帧）和 `scene-0796`（40 帧）属于完整官方 val，S0 与 S1 训练均未使用这两场景。官方 Stage 2 初始化具有完整数据预训练背景。子集适配所用数据和预训练数据应同时记录。复用官方 anchors 时记录来源，重新拟合时限定在训练场景。现有官方 Stage 2 mini 评测产物经此次复核，预测与 S0 清单的 81 个样本完全一致，NDS 0.4823、检测 mAP 0.4282、AMOTA 0.5680、地图 mAP 0.7741。运行记录位于 `work_dirs/stage2_mini_val/`。

S1 依据缓存归档内容、官方划分及 CAN 存在性预先选择。种子固定为 `0`，排除所有 mini 场景，按地点和描述中的 `night`、`rain` 做分层。缓存归档满足这几项先决条件的完整场景有 58 个 train、25 个 val。每个划分保留超过 4 秒的场景间隔，以适配原 SparseDrive 全局时间戳排序和历史状态复位，最终纳入 37 个 train、19 个 val。S1 全部位于 Boston Seaport。描述中有雨的 train、val 分别 28、9 个，有路口的分别 18、6 个，有行人的分别 3、5 个。夜间和 Singapore 在此固定划分中缺少覆盖，描述计数只作为覆盖线索。

S1 已从一份本地归档提取 15,876 个文件，六相机与 `LIDAR_TOP` 各 2,268 个，关键帧有效载荷共 3,236,099,119 B，提取耗时 61 秒。四组 HTTP 范围请求共传输 10,196,181 B，ZIP CRC、字段和时间顺序验证覆盖 56 场景的 112 份官方 CAN pose 和 steering 文件。提取完成后 S1 目录约 3.53 GB，包含隔离数据根、元数据、CAN 和清单。原转换器约 550 秒完成 infos。逐文件验收检查了相机 JPEG 文件头和 LiDAR 点记录宽度，核对 2,268 帧的相机与点云路径、场景链接、LiDAR sweeps 元数据、CAN 最近采样状态。train、val 分别有 1,466 和 746 帧存在有效 agent future 与 ego future，全部帧均有检测框和地图元素。原始 CPU 数据流水线在四帧训练数据读取了图像和 LiDAR 深度监督，并通过首末两个验证样本。检测、跟踪、运动真值读取器覆盖全部 765 个预期验证令牌，地图与规划真值读取顺序与预测入口一致。原始记录位于 `../reproduction_assets/trainval06_eb_pnp_s1/`，包括 `converter.log`、`infos-audit.json`、`pipeline-audit.log` 和 `eval-gt-token-audit.log`。

## 关键帧归档与峰值预算

以下字节数来自实际官方 S3 列表。已缓存 `06` 归档的 multipart ETag 复算通过，本地 SHA256 为 `7af5ffc6ed7b4abdaaa153180af13218fda2bc031bf4bb4c7be68e2c993239dc`。元数据归档通过 gzip CRC，本地 SHA256 为 `db48746b10e3544d5ef619eaa3d687e3960626fe1b4422ed856711da5aa7325b`。[Motional 数据发布页](https://registry.opendata.aws/motional-nuscenes/) · [nuScenes 数据说明](https://www.nuscenes.org/nuscenes) · [官方 S3 文件列表](https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/?list-type=2&prefix=public%2Fv1.0%2F&delimiter=%2F&max-keys=100)

| 归档 | 压缩大小（B） | 官方 S3 ETag |
| --- | ---: | --- |
| `v1.0-trainval01_keyframes.tgz` | 4,529,954,279 | `965b6f44bef7169320f2ed85b1b7f3ae-541` |
| `v1.0-trainval02_keyframes.tgz` | 4,272,745,444 | `8972b54a8da93c0c96b981fea362f74d-510` |
| `v1.0-trainval03_keyframes.tgz` | 4,249,901,872 | `87e3993f9e2bfec2c8a5ee90939517af-507` |
| `v1.0-trainval04_keyframes.tgz` | 4,562,843,980 | `e17b78cf069d759526d5b468d4c2e35e-544` |
| `v1.0-trainval05_keyframes.tgz` | 3,957,488,692 | `000e9d84159b01b86ade6f4a1f4b9093-472` |
| `v1.0-trainval06_keyframes.tgz` | 3,856,821,591 | `85ac1d7e9c58a9ef6ca589e2ffb8b0d0-460` |
| `v1.0-trainval07_keyframes.tgz` | 4,177,675,764 | `9c3a8f5460768ce0cb14d7e3b6c84b92-499` |
| `v1.0-trainval08_keyframes.tgz` | 4,282,633,755 | `272ba6e37b421ea8c98e829fcd841003-511` |
| `v1.0-trainval09_keyframes.tgz` | 4,814,177,310 | `fc9cf39a828dd65d4c108a688b1cf0ec-574` |
| `v1.0-trainval10_keyframes.tgz` | 6,198,448,085 | `95c7e9f3343227e69841054c0fc29553-739` |
| `v1.0-trainval_meta.tgz` | 461,678,030 | `fd4ea76d8701fb567a67a65025d0b022-56` |

十份关键帧压缩包合计 44,902,690,772 B（41.82 GiB），本地已有 06，未缓存的九包合计 41,045,869,181 B（38.23 GiB）。S0 和 S1 分别实测每帧七路传感器载荷 1.437 MB 和 1.427 MB。按较大的 S0 比率外推，6,019 帧完整 val 约 8.06 GiB，34,149 帧完整 trainval 约 45.71 GiB。地点、相机 JPEG 大小和点云密度会改变实际体积，估算应随每包提取结果更新。

逐包峰值还需计入最大单包 5.77 GiB、展开元数据约 2.5 GiB、地图、CAN、infos、anchors 和转换临时文件的初始预算 2 GiB、新训练检查点 8 GiB 及工作余量 15 GiB。按此计算，S2 需约 41.3 GiB，S3 需约 79.0 GiB，其中含后续训练文件的预留。用 `du` 复测单包和实际产物，按 `df` 可用字节动态调整。后续测得 78.62 GiB 的可用空间已接近 S3 估算峰值，S3 需要重新核对预算和写入增长。先保存全部归档再解压时，光是新归档和 S3 关键帧就约 83.94 GiB。官方 CAN 目录及 devkit 黑名单核查表明，150 个 val 场景都可取得所需 CAN 项。官方 train 有 15 个场景在 devkit CAN 黑名单中，处理完整训练时应追踪原转换器对此的行为与样本计数。此次仅执行了缓存 06 的本地提取和 S1 的少量官方 CAN 请求。

## 转换、评测与恢复

Stage 2 训练配置使用 `LoadPointsFromFile` 读取当前 `LIDAR_TOP` 关键帧以构造辅助深度监督。六路相机、标定、ego pose、标注、可用 CAN 和地图均保留。转换器沿 LiDAR `sample_data.prev` 链保留至多十个 sweep 的元数据，时序采样用首帧的空 sweeps 分组。当前 pipeline 无 sweep 点云读取，因此原始 sweeps 二进制、Radar、LiDARseg、Panoptic 和 test 包可以从本次开发子集归档提取范围中省略。[训练配置](../../../projects/configs/sparsedrive_small_stage2.py) · [转换器](../../../tools/data_converter/nuscenes_converter.py) · [数据集与评测](../../../projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py)

已有 `reproduction_assets/trainval_interface/fetch_keyframes.py` 的 06 下载实现记录 HTTP 范围、分块摘要和已完成分块，整包复核长度与 multipart ETag。S1 直接复用相同归档及清单。后续推进 S2 时，可先按官方 `scene.json` 与 `sample_data.json` 固定 6,019 帧，逐包匹配 tar 清单，限制每次仅提取清单中的 `samples/<channel>/<file>`，核对场景完整性及每个目标文件后记录已完成分片。新分片沿用长度、ETag 和范围日志做断点恢复，并在每包前重测峰值预算。不足时保留已完成的数据。旧归档、权重和训练产物全部保留。

重建固定 S1 清单时，使用 [子集构建器](../../../scripts/build_nuscenes_keyframe_subset.py) 的 `--seed 0`、默认 4 秒间隔、完整官方 trainval JSON 和本地 `trainval06-archive-inventory.txt`。已生成的 tar 成员清单为 `manifests/trainval06-archive-inventory.txt.members`，CAN 场景清单为 `manifests/scenes.txt`。从校验过的归档用 `tar --no-same-owner --no-same-permissions --keep-old-files --verbatim-files-from --files-from <成员清单>` 提取到隔离数据根。复用 `reproduction_assets/trainval_interface/fetch_subset_can.py` 按场景抓取 pose 与 steering，并保存输出 manifest。保留已校验的 S1 原始文件时，可直接重跑转换与验收。

从 `SparseDrive` 仓库目录核查已解压的 S1。原转换器在 `--skip-test` 下按官方 train、val 归属输出独立的两份 infos。

```bash
s1=$(realpath ../reproduction_assets/trainval06_eb_pnp_s1)
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python tools/data_converter/nuscenes_converter.py nuscenes \
  --root-path "$s1/nuscenes" --canbus "$s1/nuscenes" --version v1.0 \
  --out-dir "$s1/infos" --extra-tag nuscenes --skip-test
.venv/bin/python scripts/audit_nuscenes_keyframe_subset.py \
  --dataset "$s1/nuscenes" --manifest "$s1/manifests/dataset_manifest.json" \
  --infos "$s1/infos" --output "$s1/infos-audit.json"
```

[独立子集评测入口](../../../scripts/eval_nuscenes_keyframe_subset.py) 在调用 `tools/test.py` 前按清单核对原始验证场景和 infos 的全部样本令牌，以原 SparseDrive 评测指标执行，附带保存结果范围、样本数、权重对应运行路径和配置。可先加 `--verify-only` 校验边界与哈希。将 `config.py` 和 `model.pth` 替换为该次实验的同一配置与权重。正式 S2 使用完整验证元数据和官方评测入口。

```bash
.venv/bin/python scripts/eval_nuscenes_keyframe_subset.py config.py model.pth \
  --manifest docs/research/eb_pnp_v1/dataset_manifest.json --stage S1 \
  --dataset-root "$s1/nuscenes" --val-infos "$s1/infos/nuscenes_infos_val.pkl" \
  --work-dir work_dirs/eb_pnp_v1/s1_eval --strict-checkpoint
PYTHONPATH="$PWD" .venv/bin/python -m reproduction.summarize_metrics \
  work_dirs/eb_pnp_v1/s1_eval --subset S1
```

报表工具同时验证评价预测条数和已落盘 nuScenes 结果中的样本令牌，并在运行目录生成 `metrics_development_subset.md`。已有的 S0 官方 checkpoint 结果可用 `--subset S0` 核验和汇总。

S0 与 S1 的训练计划应按各自的 microsteps、梯度累积、optimizer updates、实际处理样本数和名义 epoch 计算，步数与 warmup、LR、checkpoint、评测间隔一同记录在实验配置。完整 val 评测的训练规模仍以对应 checkpoint 本身的训练来源为准。

## S1 固定困难分组

[分组工具](../../../reproduction/eb_pnp_strata.py) 从原始标注与验证 infos 核对样本令牌、官方实例序号和行顺序，按数据集实际 GT 掩码给出每帧的 `get_ann_info` 目标索引。以下统计使用默认的 `num_lidar_pts > 0` 和全部 765 帧。分组可以重叠。完整未来沿用 12 步原始轨迹掩码。摄影机可见性等级最低档作为严重遮挡代理。

| 固定定义 | 帧数／目标数 | 具完整未来的帧数／目标数 |
| --- | ---: | ---: |
| 距当前 LiDAR 平面原点至少 40 m | 739／5,217 | 446／1,987 |
| 当前平面速度至少 8 m/s | 330／775 | 155／273 |
| 机动车速度至少 1 m/s，上一个关键帧间隔不超过 0.75 s，全局坐标航向变化至少 15° | 9／9 | 3／3 |
| 低可见性，官方 `v0-40` 或 `v40-60` | 748／5,776 | 444／2,129 |
| 严重遮挡代理，官方 `v0-40` | 722／3,740 | 395／1,445 |
| 同一场景中，连续可用的同一身份历史少于两个关键帧，相邻间隔不超过 0.75 s | 725／4,921 | 432／2,161 |
| 40 m 内至少 15 个有效车辆目标的帧，统计其中的车辆 | 187／3,893 | 93／1,744 |
| 40 m 内至少 8 个有效行人目标的帧，统计其中的行人 | 18／149 | 4／17 |

带完整 12 步未来的快速变向目标有 3 个，行人密集帧中的此类目标有 17 个。每场景前 8 帧的 152 帧机制实验范围内，两组分别有 0 个和 4 个完整未来目标。完整成员清单、机制实验范围的成员清单及来源文件哈希保存在本地 `../reproduction_assets/trainval06_eb_pnp_s1/` 下的 `held_out_gt_strata.json` 和 `held_out_first8_gt_strata.json`。

```bash
PYTHONPATH="$PWD" .venv/bin/python -m reproduction.eb_pnp_strata \
  --dataset-root "$s1/nuscenes" --infos "$s1/infos/nuscenes_infos_val.pkl" \
  --out "$s1/held_out_gt_strata.json"
```
