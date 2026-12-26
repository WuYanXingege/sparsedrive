# 数据边界、指标和复核方式

[研究决策](README.md) · [过程证据](evidence.md) · [方法设计](method.md)

工作目录为 `PnP_Radial_Probe`。2026-12-24，Asia/Shanghai。Python 3.10.20，NumPy 1.23.5，SciPy 1.10.1，BLAS 等线程数置 1，Graphviz dot 用于方法图。CPU 复算。未运行图像主干。固定代码和原始实验清单版本为 [d77c26def76280d2f3aea060241245de40aa4c33](https://github.com/WuYanXingege/sparsedrive/tree/d77c26def76280d2f3aea060241245de40aa4c33)。

- `common.py` 约定同级 `SparseDrive`、`DynamicMotion` 和既有 nuScenes trainval 资料。本地源目录为 相应实验目录、相应实验目录、相应实验目录 和 相应实验目录。迁移后需重新配置路径及检查清单中绝对路径。压缩包不含私有阵列、逐人键、拟合参数或外部资料。已存在的上一轮目录链接需在同一工作区访问。
- `prepare.py` 校验场景摘要、样本时间、原索引、指派、扁平特征列、已启用的历史槽、身份归属和评分键。严格原 ev 由同类、终分至少 0.2、中心距离至多 2 m、匈牙利匹配和完整未来确定。训练 train.g 由原检测指派给出，与 ev 区分。主样本只要求同类行人且可对应解码行，不按未来长度过滤。训练用当前平面残差，独立存放评测数据。所有历史槽的具体核验数为 308,843。
- `ridge.py / fit.py / apply.py` 实现嵌套正则选择、闭式求解和所有已解码行人的折外应用。数据、模型和输出逐层保存摘要。`evaluate.py` 在预测完成后读评测行。`history.py / carry.py / mismatch.py` 组装旧路径并做旧运动、等预算替换和错配对照。
- `archive_scores.py` 核验旧前向审计中的 61 个输出块。仅按白名单恢复数组，复算每帧原始阈值行号，并核对历史 6,019 帧、119,063 个保留行的 A0 坐标。6,581 个严格行人又逐行核对 token、类别、检测中心、置信度与原始下标。未从其他前向借用模式分数。
- `origin.py / protect.py / magnitude.py / rank_check.py / mechanism.py` 依次为拆对、最高分保护、幅度与配对、强基线反证、误差与分布代价恒等式检查。输入先后顺序及哪些结果已经可见写在 [主方案](protocol.md)、[历史](followup_plan.md)、[起点](origin_plan.md)、[保护](protect_plan.md)、[幅度](magnitude_plan.md)、[排名](rank_plan.md)。本地摘要和时间用于追踪版本，不等于外部注册。
- `verify.py` 检查全部封存文件、40 组外折岭回归的内折选择和正规方程残差，独立计算 20 行主表误差，按另一种写法从排名和投影重建两组最终动作，复核几何中心、位移、最高分路径、全程漏失、CRPS 与 ES。执行结果见日志。未把对照组全部重新训练一遍来估计训练波动。

正的 gain 一般表示前者优于参照。误差类为参照减方案，覆盖类为方案命中减参照。`rank_contrast.csv` 和 `magnitude_contrast.csv` 每行比较径向规则相对该行 arm 的差值，不能把 r、loss 当作相对 A0。`decomposition.csv` 的 data_cost_increase、dispersion_increase 按名称分别取增加量。报告正文的误差常转为 mm，原始 CSV 通常为 m，netpp 为百分点，risks 内 bad 为比例。r、loss、net 均为观测次数。

|表组|定位|
|---|---|
|audit、sources、online_check|计数、输入审计、按场景和方法的输出摘要|
|choices、tuning、[metrics](reports/metrics.csv)、comparisons|主方案与收窄训练域的独立结果|
|calibration、deciles、permutations、ceilings、fixed_scale|符号、幅度、可达范围和固定收缩|
|subgroups、by_log、leave_one_log|原始分组、按录制和逐删|
|overlap、transport、mismatch|前帧复用、对齐和错配|
|origin、protected、magnitude、rank|依发现顺序的所有几何规则，不代表同等确认等级|
|[rank_risks](reports/rank_risks.csv)、[rank_contrast](reports/rank_contrast.csv)、[rank_groups](reports/rank_groups.csv)、rank_log|最终强基线的风险、直接比较、标注补偿和逐删|
|[decomposition](reports/decomposition.csv)、mode_terms|计分两项、起点评分改善后的代价、各模式条件|

平面距离使用米，按 0.5 s 共 12 步预测 6 s。minADE 和 minFDE 可由不同模式取得。全程命中先对每条路径取最大误差，再跨模式取最小，结果 ≤2 m 即命中。ES 负向计分，路径距离按整条均方根计算，CRPS 只评价径向当前偏差。归一化分数从 `trajs_score` 得到，未经概率校准。等权也单列。jump 为原检测中心到首个未来点的距离，jump15 为六模式中该距离超过 1.5 m 的比例。没有把该阈值当作运动学可行性判据。

开发集每折 8 条录制有放回整簇抽取，含无严格评测行的录制。历史集从 18 条录制整簇抽取。共同样本配对、观测数加权，5,000 次，种子 20261224，取 2.5% 与 97.5% 分位数，分母为零的重采样不计入该子组。报告录制方向、等录制平均或逐删结果辅助判断。区间不含拟合、预训练、事后选型、方法数量的影响。没有独立测试或多重显著性承诺。
