# SparseDrive 原生行人 EPA 核对口径

以下为静态源码审查，依据本地 SparseDrive 提交 `d77c26def76280d2f3aea060241245de40aa4c33` 与该项目虚拟环境内的 nuScenes devkit。文中 A0 数字摘自固定提交的原始记录。本说明没有读取二进制缓存或执行评分器。

**原生 EPA 需要恢复所有送评行人框。** 先保留原始检测分 ≥0.2 的所有行人，包含原来未配对、没有未来或在 40 m 外的框。若平移了检测中心，从过滤前的全量预测重做距离过滤和两轮独立匹配。只平移候选轨迹且中心不动，则原来距离过滤和第一轮匹配应不变。两轮都不能继承研究用的匈牙利配对。

| 本轮流 | 同源材料，均相对 SparseDrive 的 docs/research | A0 行人命中、FP、GT | 原始行人 EPA |
|---|---|---:|---:|
| 开发，3,594 帧 | `pnp_dynamic_motion_v1/export.json`、`native.json` 中 A0 的 counts 与 logs、`native_metrics.csv` | 8,568 / 2,099 / 11,658 | 0.6449219420140676 |
| 历史，6,019 帧 | `oracle_motion_state_v1/shared_forward_audit.json`、`native_log_counts.csv` 的 A0 行人行及 `bottleneck.json` 的 A0 行人项 | 11,903 / 4,959 / 23,500 | 0.401 |

历史流使用 `reproduction/omsia_eval.py` 第 44–52、95–111、129–132、154–159 行冻结的原始顺序和输出。`omsia_score.py` 第 9、12–25、64–96 行复用了 `upm_epa.py` 的核算函数，同时把工作目录指向 `oracle_motion_state_v1`。**不能用 `upm_pnp_v1/historical_epa.json` 的同名 A0**，它对应另一遍前向。若借用其他同分割缓存，只可核实原生 GT，并逐帧比类别、全局中心、点数、未来长度及轨迹顺序。预测始终取同源冻结流。

开发集原始过滤后行人数为 11,665。历史流可逐项对账第二轮的候选事件。全长、短未来和无未来候选分别有 6,589、7,936、752 个，没有近邻和近邻均被占用分别有 3,475、1,068 个。过滤后 GT 的全长、短未来及无未来数分别为 10,038、12,308、1,154。

- 以帧 token 与原始 300 框中的解码行号 j 为键。`history/local/{dev,archive}离线文件` 的 start 按帧分段，保留所有类别过分数线的框。按 cls=8 取行人，顺序应与 `local/{dev,archive}离线文件` 原始数组的 token、pos、box、score、Y 一致。`extend.py` 第 51–55 行的函数即使关闭未来筛选，仍仅返回原配对成功的框，不能用这一子集送评。若方法需要拟合统计或检索邻居，须凭推断时可见量给所有框做选择，不能根据旧配对、未来长度或是否已有研究行决定是否处理。
- `reproduction/pnp_dynamic_motion_v1/score.py` 第 23–50 行的 p.row 是帧内所有类别按分数筛过的紧凑行号。`reproduction/upm_epa.py` 第 18–30 行的 p.row 是原始解码行号。历史的 p.flat 要在所有类别过线行上按各帧偏移换算。直接按行人表的局部序号索引这两类缓存会错位。开发 native.json 的 sha 是按帧累计原始 DET 字段和轨迹字节，不能用作 离线文件 文件哈希。
- `docs/research/pnp_full_validation_v1/resolved_config.py` 第 657–659、763–770 行给出实际类别顺序和门槛，覆盖数据集类的默认类别顺序。按 scores_3d 筛选，保留原序。每帧最多 500 个送评框是反序列化前后的数量约束，原始解码仅 300 个。不能再按轨迹分数筛选模式或优先级。
- 输入框前三列为当前 LiDAR 系中心。若修正量为平面向量 Δ，保留 z，先做局部平移，再把三维中心变换到全局。用列向量记作 `pG = R_ego2global (R_lidar2ego (pL + [Δx, Δy, 0]) + t_lidar2ego) + t_ego2global`。过滤条件为 `norm(pG[:2] − t_ego2global[:2]) < 40`，使用当前 LIDAR_TOP 采样时的自车位置。合成变换 T 的平移列是雷达传感器的全局位置，不能替代自车位置。仅有 `history/local/*离线文件` 的 T 时，需另取同帧 ego 位姿或已核实的雷达到自车外参。保留原始预测精度，复查紧邻 40 m 和 2 m 边界的行。
- `projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py` 第 680–702、730–759、1036–1127 行指明运动评测格式化时关闭早期类别距离过滤，只将框变换至全局。轨迹直接保留当前 LiDAR 系的绝对 xy，每框六条、每条十二步。若策略指定部分模式平移，就只在这些模式的绝对坐标加一次 Δ。移动框本身不会触发格式化器自动平移轨迹。

- 原生 GT 的中心直接取标注全局坐标，顺序依 sample 的 anns。行人类包含成人、儿童、施工人员与警员。当前帧 GT 也应用 40 m 严格距离门槛，并剔除 LiDAR 与 radar 点总数为零者。仅 LiDAR 无点、radar 有点者保留。预测的 num_pts 默认 −1，不要求有回波。参见 `motion_utils.py` 第 106–158、218–276 行，devkit 的 `eval/common/loaders.py` 第 180–251 行及 `eval/detection/configs/detection_cvpr_2019.json`。
- 调用 PredictHelper 取未来六秒的 next 标注链，当前帧之后最多 12 个点，时间差严格小于 6.15 s。未来 xy 先按当前全局目标偏航转入目标坐标，再用该目标在当前 LIDAR_TOP 下的中心和偏航转回本帧平面。此过程与直接用三维变换处理未来中心不保证逐点相等。不能用训练 infos 的累加轨迹代替原生真值。参见 devkit `prediction/helper.py` 第 12、37–73、116–156、182–212 行。
- 可核验的 GT 来源包括 `facs_pnp_v1_1/train_labels/离线文件` 按本批帧 token 选取的 GT，及验证分割的 `离线文件` 中 GT。相应 SHA-256 见各自 `docs/research` 项下 `experiment_manifest.json`。GT 构建见 `reproduction/facs_match.py` 第 109–134 行，按六秒生成，过滤后保留原始 annotation token。先按帧和 GT 顺序核对身份，位置改变后的配对需重新计算。
- 在同一帧内，按检测分降序，同分时原行号大者先。同类未占用 GT 中取全局平面中心最近者，等距时取原序最早者。第一轮仅当中心距离严格小于 2 m 时占用，否则记 FP。第二轮清空占用表，重新找最近未占用者，除中心条件外，还要求六条模式中至少一条在最后有效步的 FDE 严格小于 2 m。有效步数为 GT 长度与 12 的较小值。失败不占用，也不尝试次近者。无未来的 GT 仍进分母和两次近邻搜索，可以在第一轮被占用，在第二轮无法命中。
- `EPA = (第二轮命中数 − 0.5 × 第一轮 FP 数) / 过滤后 GT 数`。跨录制先合并三项计数，再计算比例。此处使用 `projects/mmdet3d_plugin/datasets/evaluation/motion/motion_utils.py` 第 336–354、372–423、454–487、507–515 行返回的 EPA_。`motion_eval_uniad.py` 第 90–107、117–131 行明确选取第三个返回值。全程 2 m 漏失、固定身份六秒成功、检测 TP 都不能直接替代该指标。

当前缓存能支持逐行恢复，前提是同时具备未过滤预测、帧索引、标定与自车位姿及原生 GT。修改框之后，原来过滤掉的框可能重新进入，已保留的框也可能退出。建议逐行核对原始预测、过滤前后集合和两轮配对，并按录制对账原 A0。以上固定提交的汇总表只能证实计数和比例，无法单独证明每一行指派一致。若仅按源码等价复算且未运行原生评分器，应报告为原生口径复算。
