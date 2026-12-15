# 复算、验收与字段

基点 c75381024532295df3fc1695df111e5fa1f607f2，预注册 ed072da9788a1724d33d551eef39e40b8ca528d4。最终代码以本分支 git rev-parse HEAD 为准。独立 Identity 工作树软链原 SparseDrive 的 .venv 和 ops 扩展。旧目录 /home/ee615/facs_pnp_v1_1 只读，需原 val、val_inputs、val_labels、锁定预测及策略、归一化与 J 终点权重，以及 /home/ee615/pnp_full_validation_v1/nuscenes/v1.0-trainval 原始表。新目录 /home/ee615/facs_identity_audit_v1。

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
r=/home/ee615/facs_identity_audit_v1
mkdir -p "$r"
for stage in units seal native_check replay stats detail report finalize
do
  /usr/bin/time -v .venv/bin/python -u -m reproduction.identity_audit "$stage" >>"$r/$stage.log" 2>&1 || break
done
git rev-parse HEAD
git ls-remote git@github.com:WuYanXingege/sparsedrive.git refs/heads/research/facs-identity-audit-v1
```

按阶段从失败处继续。实际通过同一模块的函数调用执行，native_check 串行逐策略存档并跳过已完成项，可与独立 replay 并行。重做全流程应使用相同输入和空的新输出目录及独立文档副本，避免复用旧 native.json。全量场景逐片加载，原生评测聚合单组有效格式化对象。stats 首次对随机均值作严格浮点相等检查失败，改为均值误差 <1e−8，实际逐帧计数仍强制整数相等。另修复汇总字段重名与出界行支撑字典缺键，未改变冻结策略。资源为各进程实测峰值及各次尝试耗时，不能相加视为并行墙钟时间。

## 核验边界

458 个文件核验旧清单摘要，原解码行经 top 查原 query，核对类别、p×q、原生预测行轨迹、动作池顺序、预测实例 ID。旧流没有保存所有未过线 query 的完整 ID，沿用旧导出映射。chosen 为全局索引，−1 拒绝。GT annotation_token 对照原 sample_annotation 的样本及全局平移，再取 instance_token。按合并类匹配。预测原类敏感性只改图，strict 统计按原 GT 类取合并匹配的子集。中心用全局 XY，未来误差沿用当前 LiDAR 坐标系。原生范围资格用已格式化并过滤后的预测行，B3 仅作离线诊断。无邻居的有效键仍计入预算。

部署函数只接收冻结窗口、预测分数、原生有效行与当前几何。特权函数只另接收当前身份、类别和中心投影。实际清空评价字典、未来轨迹和双射重命名后复算。图中多行可指向同一实例，empty 无共同背景身份。N 只需覆盖本次已缓存原集合和可挑战池。P4 的 conservative 遇到 S 或换入行中有未知即保留原动作。P8 单独在 seal 之后生成。支持半径改变不改变评分半径。

原生评分从已格式化预测对象开始，在 MotionMetricData 构造时只读 accumulate 局部整数 H、FP、GT，调用原构造器并校对 EPA_。查看 [parity](parity.json)。没有重新执行图像解码或从原图复算全部任务。独立回放按原行与分数降序，中心与终点占用独立，最后有效步严格 <2m，失败不占位也不转向次近。有效行 TP+FP 恒等，严格组按交换原类及合并类验证。独立全程覆盖只接受同一模式 12 步误差均≤2m，再求最大基数。E4 直接枚举 g、h 的两条不同支撑边验证同时可覆盖，其他连通分量不影响可行性。另求删除 g 前后全帧最大匹配差，未将两条边存在解释为任意最大匹配都选中该对。

## 字段索引

- [清单](manifest.json)、[资源](resource_summary.json)、[动作封存](seal.json)、[原生计数与输出摘要](native.json)。本地 sealed.pkl 按 meta 的样本类顺序保存决策、分层、歧义、扰乱统计与当前图。mapping.pkl 为 annotation 到 instance 和动作行追踪。场景分片为动作台账及以样本和标注为键的真值表，变化下标经 uid 对应，未换帧由全量封存及 A0 补足。
- [策略汇总](summary.csv)、[逐种子](oracle_policy.csv)、[分类预算](budget_by_class.csv)、[逐录制](log_counts.csv)。策略最后一位为 seed，A0、P8、raw 例外。B0/P0 复用 A0，P1 复用 B2。LB、QB、LP、QP 为对应头，RB/RP 为对应 R 轨迹的 B2/P4。ordered 为保序 P4。P45 同时保护支撑和容量。coverage 是全程唯一覆盖率，path 在分类预算是数量，commonADE 为有未来共同中心匹配 GT 的均值。accept_frames 分母为 6019，拒绝率以对应 B2 为参照。filter.csv 按 pass/drop/grow/neither 给出 B1 贡献，某状态无动作按零。
- [目标变化](gt_transition.csv) 的 GT、instances、frames、swaps 分别为观测数、跨帧唯一实例数、组出现帧数及这些帧的交换次数。far、dense、low 为远距、密集和低可见。new/lost 的 none、endpoint、blocked 为三种互斥原因。跨帧增减实例集合见 instances.csv，两集合可重叠。[动作交叉](action_cross_table.csv) 中 recovered_missing 为原无中心恢复，new_other 为新增非重复 FP。donor.csv 将原重复 FP 与其他出让行分开，sources.csv 按动作状态拆分重点组。identity_support.csv 的 shared/distinct 等描述换入与换出两行，E3 则另查保留行。evidence.csv 各率分母为 E1，cap 与 pair 和 E2/E3 有交叉。
- [配对区间](paired_ci.csv)、[逐一剔除](leave_one_log_out.csv)、[随机对照](negative_controls.csv)。car_gap 为远减近、pedestrian_gap 为密集减非密集，每千 GT 命中变化。5000 次同步按 18 录制有放回重采样，先重聚合后算差再跨 seed 均值，invalid 记录零分母。随机用同层同数量选取预先算好的动作差量，random_distribution 为各次波动，random_by_log 为录制均值。组间区间是开发性诊断，不覆盖重训或独立域。
