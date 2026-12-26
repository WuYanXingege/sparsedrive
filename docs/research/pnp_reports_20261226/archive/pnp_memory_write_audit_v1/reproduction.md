# 复现与字段

初验出现 CPU/CUDA 比较设备错误，统一在 CPU 比较。原 packed CUDA 前向 atomicAdd 重放没有通过逐值检查，改成每个输出通道按固定顺序累加，保留采样和权重公式，重新编译后从首场景重新验收，全 D 均使用新实现。浮点舍入可与旧运行不同。verify 初次对包含 val 的 250 场景总清单查 T2 表触发 KeyError，按既定角色过滤为 100 场景，未变动实验样本。

文件名前缀 train 表示 D。场景分片为协议签名、逐帧 (audit, outs)、资源。t 为 token，time 微秒，a 含框和速度，c 原类，p/q/s 依次为分类、质量、乘积，hist 是比较前衰减量。stats 为写入行、置换前驱、原范数/新范数/改变量/余弦/层归一化差。intervention_strength 这些值为和，除以 n 得均值。缺组沿用 A。single 的 H/E 后缀为行号。离线文件 留本机，含按录制计数、漏斗、单行记录、阈值资料与案例。

single_step_metrics 中 new/lost 相对 A，strict 是连续空间支撑，short 表示不足四帧，far_dense 是 ≥30m 车辆或 2m 内另有同类 GT 的行人，near_sparse 取补集。dADE、dFDE、dMR 为共同目标差之和，除以 common。paired_ci 中 H 与 FP 为归一化贡献，equal 为各帧同类取较小输出数后重新匹配的 EPA 差。controls 在分数 ≥0.2 的可达前缀内取最接近 A 的 FP，同分不拆，gap 保留余差。trigger 与 single_row_effects 用 A 减干预误差，正值改善。free 是自由中心匹配，fixed/source 要求同一 A 行或来源槽两边都经过筛选且接近 GT。日志级重复抽样使用同一权重矩阵，零分母记缺失。各臂共同目标集合可能不同，二者对 A 的误差变化之差不等于共同配对误差。
