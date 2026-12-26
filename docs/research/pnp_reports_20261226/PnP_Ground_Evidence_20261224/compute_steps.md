# 冻结输出、传感器观测与原生行人评测的复算顺序

本附录覆盖从历史帧重建到 `native_lag.py` 和 `refit.py` 的计算。命令按当前代码依赖整理，依据脚本和已有日志逐项核对。没有在空目录中再跑一遍整套命令。完整复算依赖本机的原始数据、归档和上轮中间结果，仅有报告压缩包无法生成原始观测。

从本轮根目录开始，在同一 Bash 会话中按节执行。以下路径以与 `SparseDrive` 同级的一份独立复算副本为准。保留原报告和日志用于对照。多个程序会写入所在副本的同名结果，尤其是 `reports/`，不要把副本的 `local/` 链接到历史项目。后续各节的括号会限制切换目录的作用范围。

- study.py 经同级 `PnP_Candidate_Scoring/data.py` 调用已有适配器。保留同级 `PnP_Position_Response` 的两批输入、`PnP_Horizon_Evidence` 的短时样本与空间评测依赖、`PnP_Radial_Probe/local` 的数组和校验清单。`tube.py` 和 `region.py` 导入的旧 `events.py` 会载入已有 `PnP_Horizon_Evidence/local/sweep.so`。
- 开发流 `dev` 依赖本机 `reproduction_assets/pnp_expanded_training_v1`、相应实验目录 和原始相机、LiDAR 文件。历史流 `archive` 依赖 相应实验目录 及 相应实验目录。补充流 `cal` 和原生评测还用 FACS 导出、相应实验目录 和 相应实验目录 下固定摘要的标签。路径和样本对齐规则详见 ground/collect.py、history/history_read.py、third.py 和 labels.py。

这些命令编译随报告保存的源文件，保留断言。`generate_family.py` 是从 `tube.cpp` 生成 `families.cpp` 的维护脚本，会重写源文件，常规复算可直接编译已有版本。数值摘要或源文件签名冲突时，应比对输入版本并在独立副本生成新中间结果。

历史目录通过自己的 `guard.py` 启动，传入绝对路径。具体字段见[历史时序说明](history/reproduce.md)。`history_io.py` 生成两批帧级检测和标注核对表，`all_pairs.py` 补齐时间、场景、实例号与原始分数。`ground/geometry.py` 读取前一批帧级结果，地面几何放在历史提取之后。

[地面几何说明](ground/README.md)区分真实框投影与可见脚部。图像分支读取 RGB，并在 `dense.py` 中调用 `patch.so`。这两批固定配对要求有 LiDAR 点，三秒分别 7,330 和 11,237 行，见视图对齐与历史读取核查。`dense.py` 可复用签名和索引匹配的分块，重用分块时耗时不代表首次计算。

**历史文件写入记录。** 早期一次交互式导入误执行了旧 `transfer.py` 的顶层代码，写回两份旧派生缓存。当前顺序仅运行本轮的 `history_transfer.py`。根目录 region.py 在主网格上会读旧的 `离线文件` 及 `离线文件` 核对基准。前者属于写回文件，不能把它当成独立的事前校验值。见[事故和恢复核查](history/audit.md)与重放记录。不要在交互会话里导入旧转移脚本。

- `returns.py` 读取历史帧索引和原始扫描，输出 `*离线文件` 与 `*离线文件`。`lag.py` 的结果供 `fusion.py` 和后续原生延迟试验核对。[rematch](rematch/README.md) 为所有候选保存旧配对、重配对及逐点框内关系。
- `extend.py` 合并 `allpaths.py` 的全部预测与重配对索引。加入零点标签后，开发、历史三秒有效数为 7,580 和 11,441，六秒为 4,525 和 6,680，见扩展日志。`measurement.py` 需读 `rematch/local/*离线文件`。`estimate.py` 产出 `*_post_*.npz` 和 assigned.csv。[精确删点复核](exact/README.md) 同时依赖上述缓存和原表。
- 可在此处按[等量历史步骤](history/matched.md)运行历史配额分析，再按[事件复核步骤](history/matched_event_reproduce.md)制作两个支持范围的卷积核并做重复抽样。其 `matched_event_lock.py` 同时读取 `*离线文件`、`*离线文件` 和历史抽样结果，不能提前到第 2 节。该支路单独校验原始数组的摘要。

`families.py test` 需要先有 `tube.py --series main` 的 10 cm 结果，逐项比对共同方法的前三项代价。`precision.py` 补同相位网格。完整 shape_summary.py 读取多组种子、半径和时长，`quick` 仅供中途查看。`horizon.py` 的参数先是网格间距，再是附加方差缩放系数，零缩放会复核原来各时刻的结果。见分支交叉核对、形状汇总及 growth.csv。

`beamdata.py` 调用 `cone.so` 生成分块。`beam_gpu.py` 在 `torch.inference_mode()` 下计算射线证据，有 CPU 抽查，见开发与历史日志。`beam_eval.py` 带流名才做投影，无参数时汇总两批表。确认两批独立输出后再执行 `coverage.py`，后者写入原生打分使用的 `*离线文件`。

`joint.py` 在其他开发录制中取参照人。`energy.py`、`joint_space.py` 分别评分轨迹与区域，`align_near.py` 检查空间网格相位。`adoption.py` 产生共同移动的代价。`six.py` 读取主设置及两种邻域大小的结果，`six_report.py` 生成 `*离线文件` 供同数量几何对照和原生评测复用。

此处的 `labels.py` 位于本轮根目录。`third.py` 要先读两批 `*离线文件` 验证交集，并使用开发视图索引和开发标定样本。补充流三秒、六秒分别有 1,507 和 1,064 行。补充流日志记录了当前配对与三秒筛选。`third_report.py beam` 已含投影与全体预测控制量，`space` 含补充流的联合区域计算。`cheap.py cal` 统一汇总三批。

[原生口径](native_notes.md)使用另一个分母。三批原生行人真值数为 11,658、23,500、2,085。标签核查记录了历史标签的两套额外核对，导出对齐记录了历史流 19,820 条送评行人预测的核对。`crossover.py link` 只运行导出比对，后续无参数调用才计算命中交互。`native_contrasts.py` 还需读取纯相机原生表，在后续相机试验完成后汇总。

上述顺序运行三个分片。每个分片按迭代号模 3 分工。第 0 轮原样复现，接着逐一删除 40 条开发录制，再进行 320 次按折缩减，见 [refit_plan.md](refit_plan.md)。每次会保存代码摘要、可用录制掩码和 50 条汇总。已有同名文件只在代码摘要和掩码一致时复用。纯相机复算另有独立分片，待两组均完成后再运行 `refit_summary.py`。现存对账日志中，本节共 18,050 行，原样重算核对 200 项，最大绝对差为零。

| 早期日志 | 问题与修正 | 后续核对 |
|---|---|---|
| 历史导出 | 历史缓存采用单精度。把中心统一转为 float32 后逐值核对。更换本地读取适配器后仅检查已有结果，未再次全量提取。 | 历史读取 |
| 测距 | 初次读取请求了 `离线文件`。现用 `dev` 与 `archive` 作为流名，先生成两批回波。 | 测距重放 |
| 延迟 | 汇总参数次序错误，集合传到了要求方法字典的位置。 | 延迟重放 |
| 扩展 | 空类别数组比较产生错误形状，统一按字符串类型生成行人掩码。 | 扩展重放 |
| 查表 | 对照函数 `costs` 未导入，改用 `impact.py` 的共同代价定义。 | 查表重放 |
| 分布形状 | 生成的多分量实现与原核不符。修正分支后，先在每批 250 行上交叉检查，再处理全量。 | 复核 |
| 全体预测 | 历史射线投影尚未写出，等待 `离线文件` 完成。 | 全体重放 |
| 补充流 | `cls_scores` 保留质量重排前的次序。复算用按预测对齐的 `p`，检验原集合、框顺序及逐项 `scores_3d = p × q`。 | 补充重放 |
| 缩减参照 | NumPy 整数不能直接序列化进 JSON。转成原生整数后重跑第 0 轮。 | 分片 0和汇总对账 |
