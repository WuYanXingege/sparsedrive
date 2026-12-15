# 运行、核验与恢复

在固定基点独立 worktree FACS 内使用原 SparseDrive Python、同版本编译扩展及锚点。将 .venv、data/kmeans_eval、ckpt/sparsedrive_stage2.pth、work_dirs/gdc_pnp_v1 和 projects/mmdet3d_plugin/ops 的扩展分别软链到相邻原仓库的同名资产。外部资产按原 T2、完整验证及 MomAD 清单挂载。无需下载。以下仅用于隔离的新复现目录，勿覆盖已完成归档。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
r=/home/ee615/facs_pnp_v1_1
mkdir -p "$r"
py=.venv/bin/python
"$py" -m reproduction.facs_monitor $$ >>"$r/monitor.log" 2>&1 &
"$py" -m reproduction.facs
"$py" -m reproduction.facs_history
"$py" -m reproduction.facs_export train
"$py" -m reproduction.facs_features train
"$py" -m reproduction.facs_match train
"$py" -m reproduction.facs_space train
# 在新复现实验中提交预注册再训练
"$py" -m reproduction.facs_learn
# 提交 lock.json、训练和校准表后再读取验证流
"$py" -m reproduction.facs_export val
"$py" -m reproduction.facs_features val
"$py" -m reproduction.facs_match val
"$py" -m reproduction.facs_space val
"$py" -m reproduction.facs_policy
"$py" -m reproduction.facs_extra
"$py" -m reproduction.facs_eval
"$py" -m reproduction.facs_eval score
"$py" -m reproduction.facs_wide
"$py" -m reproduction.facs_stats
"$py" -m reproduction.facs_figures
"$py" -m reproduction.facs_momad
"$py" -m reproduction.facs_archive
```

已归档版本有防重复导出和训练锁。复核已有输出直接从 stats 开始。完整从头执行须在空运行目录与独立分支中将历史 stream、lock、native、wide 四类结果清单另存，保留当前修复和预注册内容，不能用新数字改写本版。实际运行用每阶段独立日志，导出与特征和矩阵按已完成场景并行，装载后验证全量分片哈希。推理中断没有帧级续跑，需保留不完整现场，在独立路径重建整条对应冻结流；轻量头只存终点，训练未完成不能拼接曲线。评分中断可同流重启 eval score，按动作和 R 版本摘要复用已完成结果，再依次运行 wide、stats 和 figures。检查用以下命令。

```bash
tail -n 5 "$r"/{exportval,eval,evalscore,sequence}.log
tail -n 2 "$r/resources.jsonl"
du -sh "$r"
df -h . "$r"
git rev-parse HEAD
```

## 数据边界及修复记录

- [基点历史复核](history.csv) 用同一旧流事件和排名前缀重新聚合，逐点断言历史曲线。等 FP 取不超过该 FP 的最长前缀，可能越过同 FP 的 TP。F0 新增 5028，原有未来无中心恢复 3601，FP 增加 20978。F0/F1 在各自高 FP 点相对放宽阈值 A0，行人 +0.005277/+0.004979，车辆 −0.000567/−0.000083。约 88% 空间支撑没有扣全部竞争。旧审计仅存 p/q、delta 等，缺次高 logit 和可复算旧流的视觉特征，不能精确施加减 log(3) 再按次高 logit 保类的限制。未作猜测。I/M/F 不跨流拼接。
- 首次训练在参数初始化摘要转换时因 requires_grad 报错，零更新。仅在摘要 detach，梯度路径不变。预注册 f3ef54a3ebab01a06bfc1514c65549ec23065a05，锁定 5d7fe5892d3f7f5732d91b757969e90e64af773d。无额外头训练。
- 预注册后审计发现放宽全池参考有 38 个入选行未进入紧凑邻域。改为从本轮同流原始 300 行独立格式化并重新核对。可选 JR 组合曾把动作键误写为 R，修复为对应 J 并断言逐帧相同。保留原日志，额外参考以 wide.json、组合以最终 native.json 为准。重新回放固定输出并核对摘要，未改变策略。没有根据 val 调参。
- 运动阈值用 scores_3d。检测解码的 cls_scores 仍是乘中心度之前的原顺序，不能当对齐后的 p。ID 回查原始行，核验 p×q、框、类别、六模式分数及轨迹。轨迹是当前 LiDAR 坐标系绝对 XY，中心匹配在全局 XY。合并类先经原生范围过滤，再分配。缓存包含窗口并集的原生格式化行，使用完全相同的得分门槛，未过线只在交换后进入。评分器最终 EPA_ 用全部 GT，空未来可匹配中心、不能命中。minADE、minFDE、MR 取原生插值评测结果，转移表的逐 GT 均值不等于该结果。两类 K 和有效行仅统计运动评测类别。
- 每帧先按原始匹配依次记录 TP、H、FP、重复 FP、其余 FP。原生评测过线后最近可用 GT，中心轮未配上但附近有同类 GT 记重复。第二轮另清占用。标签文件按样本记录距离、有效近邻终点矩阵和六组 GT 下标变化，顺序为命中增、失、换配，中心增、失、换配。ΔG 由 ΔH−0.5ΔFP 无损恢复。严格 car 列以 GT 原标签限定合并匹配的子集，不解释成重跑严格分类 EPA。未报告无同流哈希支持的其他任务分数。
