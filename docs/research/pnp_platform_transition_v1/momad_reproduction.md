# MomAD 3 秒规划版实测记录

## 版本与执行范围

独立克隆 [adept-thu/MomAD](https://github.com/adept-thu/MomAD/tree/7d2247605364e1aba8d7ba4e99f57d01fc452f8c)，固定 `7d2247605364e1aba8d7ba4e99f57d01fc452f8c`。只执行 open_loop。作者 [快速开始第 79 行](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/docs/quick_start.md#L79) 指定 `projects/configs/MomAD_small_stage2_roboAD.py`。采用这一入口，未使用仓库自带的困难场景子集。

[Hugging Face 固定版本](https://huggingface.co/ZI-YING/MomAD_nuScenes_stage2_planing_3s/tree/cf1d8a203bdc89cebad766cbf466d8f130126ede) 实际文件名为 `iter_29300.pth`。下载 HTTP 200，耗时 364.30 s，1,037,425,791 字节。本地 SHA256 为 `2ff1cf97d3a421e275b4b44ad567a8a2eb526c0987db2574bd8acbee68873a8c`，与固定版本 LFS 摘要一致。每次加载先验证，再用 PyTorch 的 weights_only 读取，忽略优化器记录。元数据 iter 为 29299。checkpoint 内的配置采用 Sparse4DHead / NuScenes3DDataset 等旧名称，公开测试配置采用带 _roboAD 后缀的实现。以公开测试配置为准。1,342 个状态条目严格加载，缺失 0，多余 0，注册参数共 86,477,748。严格加载证明键与形状一致，不能反推所有训练时逻辑。

只用同一个权重。无优化器，无训练，无新增 checkpoint。使用 eval 与 no_grad，关闭主模型参数梯度。每次前向流开始和结束以键及张量内容复核所有注册参数和持久 buffer，包括 BN。场景递归状态是临时变量，单独核查。

## 运行适配

- RTX 5070 Ti 16 GB，驱动 570.133.07。复用本项目 .venv 的 Python 3.10.20、PyTorch 2.8.0+cu128、MMCV-full 1.7.1、MMDetection 2.28.2、NumPy 1.23.5、nuScenes devkit 1.1.10。无额外 CUDA/PyTorch 安装。
- 作者仓库保留原样。[prepare.py](../../../reproduction/transition/prepare.py) 在临时目录生成独立 Python 源码树，记录变更文件前后 SHA256 与本地 diff。使用 python -I，按 split 切换工作目录，检查已载入的 projects 子模块源文件路径。两个项目不在同一进程中注册插件。
- 原始 deformable aggregation 的 .cu、.cpp 和 Python 接口与 SparseDrive ffebeb4 对应源文件去首尾空白后相同。复用既有适配本卡的 CUDA 扩展。注意力仅移植已验证的 PyTorch SDPA 内核封装，保留原投影参数、头、掩码及 FP16 包装。未声称与旧 flash-attn 逐位一致。
- 作者运动头导入的配置名不存在，将该 batch_size 固定为 1。未调用的 DTW 路径改为函数内导入 fastdtw。把 np.int 别名改成 int，禁用跟踪绘图和重复保存结果。原始评测日志中的 “All Results write to” 是上游打印，实际预测文件以清单的 predictions.pkl 为准。
- 关闭外部主干预训练下载。从 checkpoint 取出检测、地图、运动及规划四组 anchor 供模型初始化。模型加载后使用 checkpoint 自身状态，未重新聚类。测试图像为 704×256，六相机，batch 1，四个加载 worker，顺序读取，固定 seed 0。仅在评分时将五个任务开关全部打开，保留作者阈值。数据集配置、模型及随机源未按分数调整。

## 真实输入与时序核验

复用已有 nuScenes v1.0-trainval 中两个官方 val 子集的原始文件、地图、标注和 val infos。将每组 data/nuscenes 软链接到对应根目录，满足规划头直接读取 NuScenes 的要求。没有复制场景或下载新场景。先按原 manifest 检查官方 split、样本、哈希，再检查加载后的时间戳、场景连续块、逐帧 prev/next 和总帧数，核对两条历史 OME 流的输入顺序。每次完整评测均从独立进程开始。S1 是开发数据，H1 曾作为录制级留出集评测，现已使用过。均不可代替官方完整 val。

[run.py](../../../reproduction/transition/run.py) 在每个场景第一帧之前重置检测和地图 InstanceBank 的缓存、ID、置信度及 DN 状态，清空 InstanceQueue 中的 agent、ego 特征、anchor、周期、状态与身份。进一步按 MomAD 头的真实字段清空 last_plan_query、last_planning_classification、last_planning_prediction、last_final_planning_prediction、last_ego_cmd。保留作者通过空 prev 重置的逻辑。场景内部不清零，逐帧确认队列元数据与官方 prev 指向前一个输入，记录检测与地图 get/cache 和队列 get/cache_motion/cache_planning。首个单独检查为 scene-0552，完整 41 帧，之后随 S1 正常经过该场景。

| 流 | 帧 | 边界重置 | 每项读写调用 | 动态预测器构造 | 与初始规划候选逐元素一致的帧 | 与细化候选一致的帧 |
|---|---:|---:|---:|---:|---:|---:|
| scene | 41 | 1 | 41 | 40 | 41 | 0 |
| S1 | 765 | 19 | 765 | 746 | 765 | 0 |
| H1 | 761 | 19 | 761 | 742 | 761 | 0 |

[作者规划头](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/motion/motion_planning_head_roboAD.py#L575) 在 last_plan_query.sum() 为正时即时创建含 LSTM 的 NextTokenPredictor。它不属于持久模型，无对应已加载参数。保留其原始随机初始化及调用，未将其当成已学习的递归网络。相同命令时实现还将对应 last_query_mask 置零。评测模式缓存按命令选出的初始规划，而非 GT 未来坐标。规划解码读取初始分类和位移，按 GT 导航命令选择分支，利用检测与运动重评分后选出最终轨迹。表中核验的是整个 3×6×6×2 候选张量，两套增量输出都先按作者约定作累加。再用 [verify_outputs.py](../../../reproduction/transition/verify_outputs.py) 读取保存的预测。S1 与 H1 合计 1,526 帧，最终输出逐帧属于输入命令下的初始候选集。两种解码队列长度为 1 的位置均恰好等于场景起点。细化计算确有执行，但不能把最终分数归因于其输出，也不能由此否定训练时辅助损失的影响。详见[源码比较](architecture_comparison.md)。

## 哪些数值可以对照

[compare.py](../../../reproduction/transition/compare.py) 对同名实现和规范化名称后的 Python 语法树做比较。[report.py](../../../reproduction/transition/report.py) 校验实际评测开关、类别、时域、图像设置、测试集和 GT 配置。忽略项限定为输出目录、数据集类后缀和本项目额外收集的 scene_token 元信息。devkit 不定义的逐类别误差（如锥桶朝向）在 JSON 中记为 null，保留字段名。加载、增强、向量化、几何工具、运动与地图评分语法树相同。主数据集差异为 scene_token 和重复写文件的控制，检测和跟踪格式化、评分函数一致。规划逐项检查如下。

- **检测与跟踪** 使用相同 devkit、十类检测、七类跟踪和原类别范围。检测沿用原排序及 0.5、1、2、4 m 中心距离 AP，NDS 沿用五项 TP 误差。跟踪先按 cls_scores（无该字段时按 scores）保留 ≥0.2，再按 devkit 的中心距离关联及召回扫描。IDS 为计数。未用检测阈值替换运动阈值。
- **周围目标** 每个预测六模态，12 步，每步 0.5 s，共 6 s。按解码框 score ≥0.2 参与评分。car 合并 car、truck、construction_vehicle、bus、trailer、motorcycle、bicycle，pedestrian 单列。按置信度降序，同帧同组、最近未占用 GT、中心距离严格小于 2 m。EPA 取实现返回的 EPA_，分子为第二次匹配的轨迹命中数减去第一次检测匹配 FP 数的一半，分母为该组 GT 数。第二次在距离条件上再要求最优末点误差严格小于 2 m，使用第 min(12,有效步数) 步，无未来时不能命中。minADE 和 minFDE 在可用未来各自取最优模式。MR 取各模式最大逐步距离中的最小值是否大于 2 m。原实现无有效未来时三误差返回 0。再经累计均值、召回插值与 calc_tp 归约。这里不使用旧实验的共同 GT 误差定义。EPA_macro 仅为两类 EPA 的算术均值。
- **地图** 三类分别为 ped_crossing、divider、boundary。沿用 Chamfer 距离，0.5、1、1.5 m 阈值，保留 mAP_normal。
- **自车** 三种命令、每命令六模态，6 步共 3 s。只计六步 GT 全有效的帧，S1 共 651，H1 共 647。L2 及两碰撞项逐步计算，表中每一列是截至该时刻的前缀均值，汇总取 1、2、3 s 三列平均。obj_col 是 GT 自车框与未来目标框相交的比例，反映数据，不能算成模型失败。obj_box_col 是预测自车框相交且同一步 GT 框未相交的比例。CSV 汇总为比例，逐步显示列为百分数，L2 单位为米。均未截断或插值模型轨迹。
- **仅 MomAD** [Consist](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval_roboAD.py#L150) 比较相邻有效输出的同索引坐标。评分器初值为零，跨场景或跳过不完整 GT 时未清空上次轨迹，也未做时间与坐标对齐。仅留存原值，不解读为论文 TPC，不参与横比。该附加量不影响 L2 或碰撞，独立于模型的场景重置。

## 低分后的只读诊断

为排查运行配置与权重不一致的问题，另行读取权重内配置的字面量、已保存的预测和静态源码。没有重新前向、改阈值或挑选场景。比较 model、test_pipeline、类别、时域、模态、图像尺寸和归一化后，非空配置值差异只有检测头类型名和关闭主干预训练文件加载。两个检测头差异中的 denoise 不在执行序列内。checkpoint 中没有 LSTM 键。此检查无法证明所有上游行为一致，例如原训练环境的算子数值和构建时版本仍不确定。

| 子集 | 每帧最高解码分的中位数 | 平均每帧 scores_3d ≥ 0.2 | 平均每帧 cls_scores ≥ 0.2 | 场景内与前帧同 ID 且均达运动阈值 / 非首帧达阈值 |
|---|---:|---:|---:|---:|
| S1 | 0.24255 | 5.30 | 95.55 | 533 / 3,905 |
| H1 | 0.25250 | 5.98 | 80.59 | 768 / 4,420 |

[检测解码器](https://github.com/adept-thu/MomAD/blob/7d2247605364e1aba8d7ba4e99f57d01fc452f8c/open_loop/projects/mmdet3d_plugin/models/detection3d/decoder.py#L64) 将类别分乘中心度并排序。cls_scores 保存排序前的克隆，代码仅在有阈值掩码时过滤它，未按同一排序索引重排。核对两库该解码文件一致。原生跟踪格式化用该字段筛选，因此这个实现细节应随结果披露。运动用排序后的框分。没有尝试重排修正或重算指标。

以上统计包含全部解码类别，发生在评分器按类别和范围过滤前。每帧内的 300 个 ID 无重复。前后帧交集只描述解码输出连续性，不作 GT 关联，也不等同于 IDS 或召回。低分已在原始输出上有可观察的伴随现象。没有控制变量证据将其归因于权重、注意力替代、时序逻辑或任何单一模块。

## 复核与恢复

从 SparseDrive 根目录运行。环境变量 MOMAD_HOME 默认为 /home/ee615/momad_transition_v1，内含固定版本 MomAD 和 iter_29300.pth。MOMAD_SCRATCH 默认为 /tmp/momad-research-68694b77。准备脚本能从固定克隆重建临时源码树。需要沿用原始数据、OME 运行清单与本地已编译扩展。

```bash
.venv/bin/python -I reproduction/transition/prepare.py
.venv/bin/python -I reproduction/transition/compare.py
.venv/bin/python -I reproduction/transition/suite.py scene
.venv/bin/python -I reproduction/transition/suite.py all
.venv/bin/python -I reproduction/transition/verify_outputs.py
.venv/bin/python -I reproduction/transition/diagnose.py
.venv/bin/python -I reproduction/transition/report.py
```

suite 的 all 会复用已有成功记录。仅恢复评分可用 `suite.py score`，会核验预测哈希、输入和样本序列。若只有 audit.json 或预测而缺少成功记录，程序拒绝重跑，需先核验已生成结果。资源报告中的下载、磁盘基线和设备信息是本轮实测记录，不能套用到新主机。日志、配置、各次退出码、完整预测和摘要的路径见[运行清单](experiment_manifest.json)。
