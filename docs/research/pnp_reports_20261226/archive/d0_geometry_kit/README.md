# 动态车辆全程漏失复核与六模式覆盖诊断

本包依据 SparseDrive 固定提交 `d77c26def76280d2f3aea060241245de40aa4c33` 的汇总文件复算。保留结论 `HISTORY_INCREMENT_BELOW_TARGET`。不追加种子，不打开 C，不进入联合学习。D 已经用于开发，此处的分箱解读和选择上限都是事后分析。没有执行新训练或图像前向。

在速度至少 5 m/s 的 1,193 次车辆观测中，以至少一条完整轨迹在全部 12 步距离均不超过 2 m 计成功。GM 与 FM 的四种情况如下。

| | FM 成功 | FM 漏失 | 合计 |
|---|---:|---:|---:|
| GM 成功 | 426 | 10 | 436 |
| GM 漏失 | 10 | 747 | 757 |
| 合计 | 436 | 757 | 1,193 |

即使使用真值，从两组固定输出的 12 条完整轨迹中逐观测选取任意 6 条，仍有 747 次无法覆盖，MR 为 62.615%。相对 GM，极限改善为 10/1193，即 0.838 个百分点。K1 的 1.0 个百分点至少需要净恢复 12 次。理想选择仍比 A0 的 743 次多漏 4 次。此结论也覆盖整组切换和仅改分数的策略。单独给同一组六条全保留的轨迹排序根本不改变这项 MR。

这个上限限定于当前折外输出、样本和整条轨迹选择。若修改坐标、引入 A0 或其他候选、改变训练或更换数据，数值不能直接沿用。0.838 是固定样本上的选择上限，0.867 是主比较配对重采样 95% 区间上界，两者含义不同。

下表按 A0 最小终点误差分组。每组恢复和丢失均相对 A0。正的净变化表示 FM 增加漏失。当前未出现误差恰等于 2 m 的 A0 样本。

| A0 minFDE（m） | 观测 | A0 漏失 | FM 漏失 | 恢复 | 丢失 | 净变化 |
|---|---:|---:|---:|---:|---:|---:|
| [0, 1.5) | 423 | 92 | 99 | 7 | 14 | +7 |
| [1.5, 2) | 177 | 58 | 80 | 6 | 28 | +22 |
| [2, 2.5) | 116 | 116 | 101 | 15 | 0 | −15 |
| [2.5, ∞) | 477 | 477 | 477 | 0 | 0 | 0 |
| 总计 | 1,193 | 743 | 757 | 28 | 42 | +14 |

- 477 次占 A0 漏失的 64.2%。六个训练头各自恢复 0 次，每个头均有 1 次终点通过但全程失败。汇总表无法确认是否同一条观测。其中 157 次被原 R 限幅的充分条件排除，其余 320 次的可达性未知。这个限幅界不适用于 R-Free。
- [1.5, 2) 一组贡献了 FM 的 28/42 次新增漏失。该组原先成功的 119 次中，有 23.5% 转成漏失。R、R-Free、GS、GM、FS、FM 分别净增加 20、25、26、25、22、22 次漏失。按真值分组仅能回顾性解释，不得将该分组用于推理时的门控。
- A0 与 FM 的差异统计区间包含零。以上是计数分解，不能据此宣称总体上 FM 显著差于 A0。

从 per_log.csv 逐录制重算，按 40 个录制排序、配对重采样 5,000 次，含 7 个主组为空的录制。主组和至少两槽子集的 18 个差值、有效抽样数、两侧区间与逐录制删除极值均与 [paired_ci.csv](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/docs/research/pnp_dynamic_motion_v1/paired_ci.csv) 一致。主组非空的 33 个录制中，FM 相对 GM 净漏失减少 4 个录制、增加 6 个、持平 23 个。持平仍允许具体观测翻转。

| 口径 | 主比较 GM−FM，百分点 | 时间错配 I1−FM，百分点 | 模式错配 I2−FM，百分点 |
|---|---:|---:|---:|
| fast，1,193 次 | 0 [−0.855, +0.867] | +0.042 [−0.163, +0.257] | −0.084 [−0.156, 0.000] |
| eligible，970 次 | 0 [−1.043, +1.071] | +0.052 [−0.203, +0.311] | −0.103 [−0.199, 0.000] |

只有完整主组用于 K1。子集的区间仍包含 1 个百分点，不宜将主组的上界外推到子集。各项比较共享一个筛选种子，区间以已拟合的折外输出为条件。K1 未通过，次要比较均为探索性。

[原生评分](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/docs/research/pnp_dynamic_motion_v1/native_metrics.csv)中，FM 相对 A0 的车辆命中减少 30、行人命中增加 20，两个类别的误报和分母均不变。宏 EPA 差为 0.5 × (−30/49,798 + 20/11,658) = +0.000557。原生评分覆盖范围、终点规则和类别平均都不同于严格共同动态车辆的全程 MR。

[锚点生成](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/tools/kmeans/kmeans_motion.py#L73-L94)按类别对 12 步轨迹聚类。[模式查询](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/projects/mmdet3d_plugin/models/motion/motion_planning_head.py#L158-L183)按预测类别取锚点并根据朝向旋转，在初始化模式编码时使用终点。[原始 A0 路径](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/projects/mmdet3d_plugin/models/motion/motion_planning_head.py#L275-L337)叠加共享的实例特征及位置编码，[回归分支](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/projects/mmdet3d_plugin/models/motion/motion_blocks.py#L68-L73)产生六组逐步运动量。最终输出可以偏离锚点。不能从 477 次失败推断 K-means 有误或六模式塌缩。

[训练头和损失](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/reproduction/pnp_dynamic_motion_v1/heads.py#L119-L161)按有效步平均距离选出赢家，再对该模式计算 Huber 损失。[全程 MR](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/reproduction/pnp_dynamic_motion_v1/support.py#L8-L15)要求同一模式的最坏一步在阈值内。两个标准可以选择不同模式。现有研究没有单独操纵这一因素，因果归因仍待检验。

包内 `results/d0` 含真实汇总复算结果。依赖 Python 3 和 NumPy。在解压目录内执行，REPO 应指向本机保存该提交的任一工作树，命令仅使用 git show 读取固定版本。也可以用 --docs 指向对应提交中含七份原始文件的目录。每个输出目录均须是新路径，避免覆盖历史结果。

[预注册](https://github.com/WuYanXingege/sparsedrive/blob/8f29b637ce603c46dfb6e34a097dd898671b0b59/docs/research/pnp_dynamic_motion_v1/protocol.md#L243-L275)与最终提交的预注册文本已核对一致。脚本核对输入文件 SHA256。详细字段见[数据字典](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/docs/research/pnp_dynamic_motion_v1/cache_schema.md)。[严格配对表](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/docs/research/pnp_dynamic_motion_v1/strict.csv)的 recover 和 lost 相对 A0，paired_recover 和 paired_lost 相对 ref。FM 的 ref 为 GM。

这里仅提供一个问题的验证方法。A0 的 743 次漏失中，哪些可以靠六模式之间的插值弥补，哪些必须移到现有预测范围以外？先看 477 次终点偏差至少 2.5 m 的观测。同时完整报告其余 266 次，避免按结果筛选。

仅在持有原始可信缓存的本地环境执行。脚本先检查[导出清单](https://github.com/WuYanXingege/sparsedrive/blob/d77c26def76280d2f3aea060241245de40aa4c33/docs/research/pnp_dynamic_motion_v1/export.json)中的固定 SHA256，校验失败会在反序列化前退出。只读取 D 的一个文件，不导入模型，不需要 GPU，不写回实验目录。使用适配原缓存的 Python 与 NumPy 环境。若缺少缓存或校验不符，保留错误并停止。不可取消校验或自动重导。

输出只含聚合计数、涉及身份数、涉及录制数、比例、按录制重采样的描述性区间。所有诊断都用到未来真值。比例分母为相应分组观测次数。全程命中判断严格使用原始 2 m 阈值，几何参考解用 1e-9 m 数值容差。

| 失败分组中的四个互斥事件 | 如何判断 | 允许的解释 |
|---|---|---|
| endpoint_outside | GT 终点距六个预测终点的二维凸包大于 2 m | 即使任意非负加权且权重和为 1，仍达不到终点标准 |
| intermediate_outside | 终点在包络容差内，至少一个中间时刻距该步凸包大于 2 m | 只修复终点不够，至少一个中间时刻也需要超出现有凸包 |
| pair_constant | 存在同一对完整模式和同一个权重，让全部 12 步均通过 | 现有两条路径间存在满足几何标准的轨迹，能否依靠输入选出仍未知 |
| unresolved | 每步凸包均允许靠近 GT，但没有一对模式用固定权重全程通过 | 三条及以上模式共同插值是否可行未知，不能归为不可达 |

计算两模式插值时遍历 15 对，对每个时刻求满足 ‖(1−λ)yᵢ(t)+λyⱼ(t)−g(t)‖ ≤ 2 的 λ 区间，再与 [0,1] 求 12 步交集，直接验算候选。凸包外给出必要限制，两模式固定插值给出充分可行证据。方式只检验几何覆盖，不保证运动合理性或固定六条输出时的可选性。

附加各行不计入四类总和。pointwise 允许每步换一条原始模式，仅说明各时刻都有近邻。end_align 对每个模式按 t/12 线性分配其真实终点误差，检查纠正后是否有全程合格路径。endpoint_outside_and_align_pass 是两种条件的交集，可识别线性漂移就能消除的部分。ADE_winner_fails_max_error 在 A0 原本通过的 450 次中检查平均距离最小的模式有没有超出全程阈值。它仅表明选择标准可能不一致，不能解释所有原始漏失，也无法估计更换损失的训练效果。
