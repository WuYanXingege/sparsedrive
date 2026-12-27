# 四组道路表征的复核顺序

[返回研究结果](README.md) · [预先确定的条件](protocol.md)

## 训练及样本口径

1. 打开[分母复算](results/denominators.csv)，按 `split` 和 `step` 读取。第一行是旧版定义，最后一行是本轮使用的原生 FP32 回放、原始类别及有效未来掩码。各步变化取决于替换顺序，不能当成各因素独立的因果贡献。
2. 在[拟合结果](results/fit.csv)中核对三组结构各三个种子、每组 200,931 个新增参数和 1,056 次更新。三组的初始轨迹误差相同。这里的完整窗计数是训练目标，不能与验证误差合并。
3. [在线接入核验](results/live.csv)是在原网络上重复相同的六帧训练前缀，对照缓存计算与在线计算的 12 次运行。R 使用同一种子的 D 权重，仅反转相反方向通道。`trajectory_max` 以米计。`max_change_elsewhere` 检查不在道路分支范围内的轨迹与模式分数是否改变。没有新的评估样本参与拟合。

## 系统主比较

在[逐种子计分](results/system/seeds.csv)中固定 `native_class=macro`。读取 `scope=native` 的 EPA 和 `scope=full` 的 minFDE。先对每个种子计算 D 减 A、B、C，随后对三个种子求均值。核对[平均得分](results/system/means.csv)与[配对差异](results/system/pairs.csv)。原生 A 在三个对比中重复使用同一参考值。EPA 乘 100 得百分点，距离乘 100 得厘米。

检测分数与对象匹配固定，终点命中可随轨迹改变。车辆和行人各占一半权重。辅助行人检查预期无变化。R 减 D 为反转检查，不纳入是否通过三组主比较的决定。

## 干预分析

[覆盖表](results/pressure/coverage.csv)分别列出无干预、正向和负向的候选与匹配数量。[保留情况](results/pressure/retention.csv)以完整组的并集或原始完整组为分母。由于未包含全部真值，这些百分数不能代替原生检测召回率。

在[各分支均值](results/pressure/means.csv)中固定 `cohort=common`、`metric=relative_minADE` 和同一模型。用 `plus` 与 `minus` 的均值减 `native` 得 `S`。将 D 的 `S` 分别减去原生、隐特征和强度组的 `S`，可核对[配对表](results/pressure/pairs.csv)中 `condition=S` 行的 `delta`。乘 1,000 可换成毫米。

另外核对[中心和速度的变化](results/pressure/upstream.csv)。`direct` 要求三路同一跟踪身份且受到直接干预。`natural` 取原生一侧全部完整匹配移动汽车，包括在扰动时掉出交集的目标。统计按录制配对重抽，区间不能通过相减两个单独区间的端点得到。

公开版保留汇总统计和可复算的差值。原始标注、逐帧输入、个体输出、权重和带样本标识的重抽数据不在此版本中，无法直接从汇总表重新执行逐录制抽样。
