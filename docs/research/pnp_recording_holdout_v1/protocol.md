# H1 独立录制验证 v1 预注册协议

研究问题是在未用于本项目训练或开发、且与已用场景不共享 recording log 的官方验证子集上，两份 A_384 相对共享官方 A0 的 EPA_macro 差距是否重现。固定起点为 `aafe80c0c301aaf6f104dfb79945cddc95009515`。既有 S1 的 19 个验证场景全部来自 Boston；比较基准取其 scene_reset 结果。 [冻结模型及历史结果](../pnp_state_protocol_v1/experiment_manifest.json)

## 与预测无关的选择

使用官方 v1.0-trainval 的 val 场景。按已归档的 mini、S0、S1 两个 split、已知接口与机制实验和独立性清点中的实际用数构建 scene/log 排除集合。未下载的官方 train 场景不参与选取。逐个标明候选录制是否也含官方 train 场景，以限定对上游预训练独立性的表述。 [使用史](../eb_pnp_v1/dataset_manifest.json) · [历史录制清点](../pnp_joint_refinement_v1/holdout_inventory.json)

以 UTF-8 字符串 `H1_recording_v1|<token>` 的 SHA256 升序分别排列各地点的录制及录制内场景，地点按名称排序轮转。目标先覆盖最多 10 个新录制、每个录制一个完整场景，再尝试为各录制补第二个，总数最多 20。对所有选中场景的绝对时间窗施加全局不重叠和至少 4 秒间隔。记录候补顺序、跳过理由、最终记录数和地点数。选择不访问预测或分数。仅允许在首次模型前向前因明确的数据完整性/获取原因按原顺序替换，并保留记录。

## 数据与预算

读取官方元数据取得每个 sample 的六路相机与 LIDAR_TOP 关键帧文件名。保留原始标注、姿态、标定、CAN pose/steeranglefeedback、地图及 sweep 元数据和 prev 链。复用现有原始公共资产。对官方 keyframes 压缩包读取有界 HTTP 字节流，顺序解压，只写入白名单普通文件，完整性和来源按每个接收的对象、成员逐项记录。CAN ZIP 的成员范围与 CRC 另记。网络传输上限 45 GiB，包含失败与重试。新传感器有效载荷目标 2 GiB；新增落盘峰值上限 6 GiB，保留至少 12 GiB 工作盘余量。 [官方发布页](https://registry.opendata.aws/motional-nuscenes/)

使用原转换器构建只有 H1 val 的数据集。验收核对官方 split、项目已用录制、关键帧七路、CAN 和地图、原数据与 infos 的全部 sample/scene、时间递增和实际加载的连续场景块，并检查原生未来标注。冻结文件清单与摘要、实际序列哈希和 val infos 后提交预注册，再运行三组模型。

## 模型和原生指标

| 模型 | 冻结参数 | 本地有效更新 | 推理 RNG | BN |
|---|---|---:|---:|---|
| A0_H1 | 官方 Stage 2 | 0 | 0 | checkpoint 原有 |
| A384_S0_H1 | A_384 seed 0 | 384 | 0 | checkpoint 原有 |
| A384_S1_H1 | A_384 seed 1 | 384 | 1 | checkpoint 原有 |

三组均沿用 A 的原生 packed CUDA、anchor、输入和解码、eval/no_grad 及已验证的 batch=1 scene_reset。各自独立新建运行状态，checkpoint 严格加载，保留实际输入序列和每个场景切换审计。本轮不训练、不重新校准 BN。三组使用同一份 H1 验收清单，最多三次成功的完整推理。

主要指标固定为 `EPA_macro = (car_EPA + pedestrian_EPA) / 2`。分别报告两份 A_384 减 A0 的绝对差值，并并列原生检测、跟踪、车辆及行人预测、地图、规划与碰撞指标。正的 EPA 差值表示适配模型更好。保留原评测器全 H1 聚合，不对整体指标构造场景均值区间，不设性能通过门槛。

## 仅两组共同目标比较

每个训练 seed 只与共享 A0_H1 直接配对。用原有每模型独立的一对一匹配，同一 sample token 与 GT 行、同类别、解码分数至少 0.2、当前 LiDAR XY 中心距离至多 2 m、完整有效 12 步未来。分别对六模态选择最小平均位置误差和最小终点误差。报告车辆与行人各自双方匹配数、共同/独有数、有效及并集覆盖率、绝对误差、差值、贡献目标/帧/场景/录制数。

在共同目标上先计算 A_384 减 A0 的误差（米），以 **recording log** 为簇，固定 RNG seed 0，进行 2,000 次有放回重采样。抽中一个录制即带入它所有场景的共同目标；每次用目标数加权，取 2.5 和 97.5 百分位。贡献录制不足两个时标明区间不可估计。负的误差差值表示适配模型更好。区间仅描述固定模型与固定匹配下共同目标的轨迹误差，不估计整体 EPA 或训练随机性。

## 数据角色和预注册记录

H1 为“本项目此前未用于训练或开发，且与本项目已用场景不共享 recording log 的官方验证子集”。不推定上游从未利用这些数据进行模型选择。S2（完整官方 val）和 S3 沿用原定义。H1 如用于指导下一轮研究，今后重复使用须披露。最终选择和模型在首次 H1 前向前冻结；该预注册提交的 SHA 在后续归档中回填。

### 首次获取时固定的候选

本轮排除集合有 66 个场景、14 个录制。官方 val 在按录制排除后剩余 91 个候选场景、12 个录制。按上述规则选择 10 个录制、19 个场景、761 帧，需 5,327 个七路传感器文件。其中一个入选录制只有一个官方 val 场景。地点的场景数 / 录制数为 Boston Seaport 8/4、Singapore One North 7/4、Holland Village 2/1、Queenstown 2/1。未命中旧项目录制；所选录制中未发现官方 train 场景。冻结时相邻场景最短时间间隔为 20.449600 秒。

选择记录 SHA256 为 `756d35578d02ca75938b0d0c324649826617161b2813c883b2a02f8d59d71e93`；传感器白名单 SHA256 为 `080414418de6da6dccb61e9e48fba00f4b872472681ac1bb6c13f34dca05983d`；预期 sample token 序列 SHA256 为 `03cb14a783f652537bed9825e455a536c388974a17a0d22512972d9352acb778`。权重路径与 SHA256 由本机重新读取 checkpoint 确认。 [模型锁定清单](model_lock.json) · [H1 数据清单](holdout_manifest.json)

### 复核与恢复

以下入口在 SparseDrive 仓库根目录执行，使用本机已验证的环境和共享资产。选择脚本从历史元数据位置记录获取源目录，也可用 `--metadata` 指定原始官方表的目录。

```bash
.venv/bin/python -m reproduction.h1_select
.venv/bin/python -m reproduction.h1_fetch plan
.venv/bin/python -m reproduction.h1_fetch catalog
.venv/bin/python -m reproduction.h1_data --stage metadata
.venv/bin/python -m reproduction.h1_fetch fetch
.venv/bin/python -m reproduction.h1_fetch status
.venv/bin/python -m reproduction.h1_data --stage all
.venv/bin/python -m reproduction.run_h1 --stage models
```

网络账本逐请求记录接收量，已验证的成员和完整包收据可用于恢复。进程中断后，未完成的 gzip 包可能需要从头顺序扫描，重读仍占用同一预算。先检查下载清单、文件账本和剩余空间，再使用同一获取入口恢复。GPU 运行前须完成 val-only 验收并提交包含完整输入、权重、配置和统计脚本的预注册版本。

```bash
.venv/bin/python -m reproduction.run_h1 --stage suite
.venv/bin/python -m reproduction.h1_archive
```

相同预注册版本下再次调用 `suite` 会检查已有模型推理、评分收据，继续未完成的阶段。单一模型的原生 CPU 评分可用 `--stage evaluation --model <模型名>` 恢复。大文件和每组实际执行参数保存在 `work_dirs/pnp_recording_holdout_v1/` 与同级资产目录，Git 清单登记路径与校验值。

### 当前官方对象的完整性复核

公开 MD5 表与本机既有官方第 06 包的整包 MD5 存在差异，其原因尚未确定。本机重新计算的 8 MiB 分块 multipart 摘要与官方 HEAD 的 ETag 完全一致。后续远端包必须验证声明长度、完整 gzip EOF/CRC，以及整条压缩流的 8 MiB multipart 摘要与当前对象 ETag 的一致性，同时保存压缩流 SHA256、整包 MD5 和公开 MD5 的实际比较值。第 03 包首轮因公开 MD5 差异退出后会重新读取以获得完整的新校验收据，重传计入原预算。第 01 包沿用先前真实的长度、gzip CRC 和 SHA256 收据。

完整数据验收后的预注册提交为 `2b3bd654596652d8be8497295962f41650c7f4ef`。三组模型共用该版本冻结的输入与统计方案。
