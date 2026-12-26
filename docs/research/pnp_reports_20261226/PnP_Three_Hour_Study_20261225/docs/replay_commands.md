# 从冻结前向分片到逐帧核对

本页接续上游输入与冻结前向。已按当前脚本的参数解析、冻结配置、输入输出文件与实验记录核对依赖顺序。下面的命令支持顺序重放，未在整理本文时重新拟合或评测。各独立步骤的排列不代表原任务的并行启动时间。公式、数值证书及覆盖实验见[总复现说明](../reproduce.md)。

在保留同级依赖和相对路径的研究副本中操作。沿用上游说明的工作目录，若已进入研究目录则跳过首行。全部代码块共用同一 Bash 会话，保留 Python 断言。

- **复用冻结权重重评**可从第 3 节开始，跳过所有拟合命令。完整主表需要 `artifacts/first/` 的 18 个头、`artifacts/oof/` 的五组全开发集头、`artifacts/switch/` 的 20 个策略和 `artifacts/route.json`。角度与地图对照再需 `artifacts/secondary/bend_blind_{23,47,89}.pt`。三份部署用 bend 权重单独支持第 7 节的逐帧核对。
- **重建轻量头**从第 2 节开始，另保留原权重副本。当前训练脚本直接写同名权重和表格，没有断点续训。固定种子不保证换硬件或库版本后的文件摘要一致。部署加载器核对发布权重的 SHA-256，逐帧复核时应使用原始三份 bend 文件。
- **已有完整缓存**可以从依赖满足的步骤开始。普通评测会覆盖固定路径。新前向或新权重应配套独立的派生缓存和结果目录。保留上游的 `local/forward/`、`local/newlog/` 和 `extra/`。有些缓存只校验导出摘要或行号，不能据此保证它们来自同一轮轻量头。

[原始计划](../protocol.md)、[开发选择](selection.md)、[主方案锁定](locked.md)与[追加方向核查](secondary.md)分别说明选择边界。锁定方案是 `xy` 三种子坐标平均后的整车 `route` 门控。原有 `bend`、后加的角度平均和历史地图收缩应分开报告。

输入为 `local/forward/clean/train/` 的 100 场景。标签由 `streams.label` 首次按需生成。拟合只取开发录制上预测速度 ≥ 0.5 m/s 且至少有 3 步目标的行。首轮记录中开发和校准可用行分别为 4,733、475。校准只做监测。五折按开发录制划分，决策对照使用其中有完整未来的 2,606 条移动车观测。

以下开发检查可单独运行。`oracle_curve.py` 用真值替换部分运动量，仅用于机制分析。其余两条检查几何性质与前缀输入。

重建时显式给出模型名单。单独运行 `fit.py` 默认只拟合 joint，`oof.py` 的默认名单也不覆盖完整对照。

| 步骤 | 关键产物及依赖 |
| --- | --- |
| `fit.py` | 首轮配置、`artifacts/first/*.pt`、`results/cal_first.csv` |
| `crossfit.py` | `results/cv_first*.csv` 和 `local/离线文件`。折外误差用于开发比较，后续见证实验也读取该文件 |
| `oof.py --full` | `local/oof/离线文件`、分头分种子的折外 `.npy` 及 `artifacts/oof/*.pt`。省掉 `--full` 会缺少正式评测所需权重。已有 inputs 时先比对内容 |
| `nested.py` → `fit_switch.py` | 前者在代码中固定 CUDA、24 轮和三个种子，按每对折同时留出，生成 `local/nested/` 的 30 个分片。后者读取这些分片与 xy 折外预测，写入 `artifacts/switch/` 和 `results/switch_*.csv` |
| `assess_rules.py`、`route_dev.py` | 分别生成 `results/rules_*.csv`、`results/route_cv_*.csv`。后者另写正式对照用的 `artifacts/route.json` |

首次拟合配置记录的 `streams.py` 对应 初始版本。后续版本加入 MomAD 权重和可选特征字段的兼容逻辑。对照 锁定清单 时区分代码快照和权重摘要。正式 xy 使用 `artifacts/first/`，xy_blind、prefix、score、no_prefix 从 `artifacts/oof/` 加载。

每个 `run/split` 在 `local/forward/<run>/<split>/` 下有独立分片。以下先复现主表中早期已完成的部分。

在查看 clean/val 和 extra 的主结果后，研究记录追加了无显式地图的方向对照。**只有从头重建权重时才运行下一条**。它只新增 bend_blind，沿用同一开发划分。见第二批配置。

补齐其他流的主评测，再逐流读取本轮主表缓存。MomAD 的 `run` 小写，持续前相机失活 `FRONT` 不进入这两套命令。

| run / split | 原记录场景 / 帧 / 合格车行 | 解释 |
| --- | ---: | --- |
| clean / train | 100 / 4,034 / 41,506 | 主表及方向表各组只统计校准角色，缓存仍保留全流行序 |
| clean / val | 150 / 6,019 / 50,109 | 新导出的干净流，与历史 FACS 回放分开 |
| clean / extra | 27 / 1,094 / 10,874 | 8 份已有录制上的额外场景 |
| clean / newlog | 15 / 597 / 9,371 | 仅一份录制，跨录制区间没有可估计的变异 |
| rolling / val | 150 / 6,019 / 43,767 | 每五帧轮换一台失活相机 |
| momad / val | 150 / 6,019 / 19,711 | 使用该流自身的跟踪行、运动、地图与原生评分器 |

令 `tag=<run>_<split>`，例如 `clean_extra`。每个完整 `measure.py` 写 `local/primary_<tag>.npz`、`local/measures_<tag>.npz` 和 `results/<tag>_{matched,paired,counts,logs}.*`。主表已含 A0、fixed、memoryless、parallel、geometry 五个基线。只有完整 val 生成 `<tag>_native.csv`。`--check` 对 A0、geometry 和集成 route 调用原始评测实现核对。完整重放不要传 `--limit` 或 `--short`。前者跳过正式文件，后者缺少方向与其他对照，会覆盖后续脚本所需的完整缓存。

`secondary.py` 读取同一 tag 的 measures，核对已评估头的误差，写 `local/angle_<tag>.npz`、`results/<tag>_angular*.{csv,json}` 和 `<tag>_dynamics.csv`。完整 val 另有 `scorer_<tag>.json` 和 `<tag>_angular_native.csv`，`--check` 核对 bend 与 angle。`primary` 存相对 geometry 的传感器坐标差，`angle` 存车辆局部坐标位置，二者不能直接相加。动力学表由该入口调用 `physical_check.summarize` 生成。

以下命令可在 CPU 上重放。分布分析读取同一流的 primary、angle 和标签，按原分数排名并比较归一化权重与均匀权重。个体审计使用 measures 与相应的实例表，需保留 上游说明 中的 trainval 实例和类别元数据。`actor_audit.py` 的 split 只接受 val、extra、newlog。

- `results/<tag>_distribution*.csv` 给出分布与按分数取前几条的指标。训练流取校准角色且未来完整的行。`results/actor_{audit,events,effects}_<tag>.*` 转为按观测、实例或录制汇总的对照。
- `native_breakdown.py` 需要该 val 流的 labels、primary、angle、两份 native CSV。clean 与 rolling 还需对应摘要的 `local/freshcache_*.npz`，由主评测的评分器生成。MomAD 评分器在内存中构建匹配。输出前缀为 `results/native_breakdown_<run>_val`，包含 JSON 及 `_groups.csv`、`_bridge.csv`、`_confidence.csv`。已有任一文件时拒绝覆盖，复核可加 `--out-prefix results/recheck_clean_val` 并为各流使用不同前缀。
- 原生匹配与逐帧研究匹配使用不同的类别合并、关联和权重。MomAD 原生记录只有 4 个有效召回网格点。若某次重放没有有效点，分解程序把原生回退常数单列，行权重为零。原始评测器和旧归档核对入口见上游说明第 6 节。原记录的 `external/audit_momad.py` 还需要本轮 MomAD 标签、`results/scorer_momad_val.json`、`results/momad_val_counts.json` 与旧运行证据，首次创建缺失的审计报告使用 `"$py" -I -B external/audit_momad.py --save`，已有报告时校验内容。

run_transfer.py 只接受 clean、rolling、momad 的完整 val。其内部从 0 到 3 依次执行 `measure.py --check`、`secondary.py --check`、`reachability.py --iters 640`、`actor_audit.py`。例如 `"$py" -B run_transfer.py --run rolling --device cuda --from-step 0`。该脚本按编号跳过前面的步骤，不检测已有产物是否完整，也没有单步停止参数。若已按第 3、4 节逐项重放，同一流无需再用该批处理重复写入。它不含分布分析、原生权重分解和地图置换。数学实验的命令与版本见[总说明](../reproduce.md)。

先备齐 clean、rolling、momad 的完整 val 方向表和缓存。地图置换脚本按时间戳对应的样本 token 和位姿核对对齐，只替换地图折线和概率，保留检测流自身的车辆行和运动轨迹。双流和三流版本的文件前缀分别是 `map_swap_clean_rolling` 和 `map_swap`。三流版本仅按流数选择前缀，改换名单仍可能写到同名结果。

[持续失活方案](front_plan.md)只需要 clean/val 与 FRONT/val 各自的冻结前向、标签、三份 bend 权重和原生评分输入。这里直接比较 A0、geometry、angle、统一减半与基于历史地图分歧的收缩。**FRONT 不运行 measure、secondary、distribution、run_transfer 或 native_breakdown。** `agreement.py` 不接受 `--split` 或 `--check`，直接采用 val，并在完整运行时核对 agreement 的原生分值，FRONT 还核对 A0。

`agreement.py` 写 `results/agree_<run>_{matched,paired,native}.csv`、`results/agree_<run>_check.json` 和 `local/agree_<run>.npz`。只有完整流才落盘。地图置换是跨输入条件的诊断，另一流的地图在真实运行时未必可用。历史地图收缩只使用本流已观测信息。

[共享行复核](shared_rows.md)固定比较 clean、rolling、momad。它读取三流的 primary、angle、measures、标签和 `<tag>_angular_paired.csv`，还核对 `local/离线文件`。因此要在 clean 的 agreement 完成后运行，独立于 FRONT 是否完成。输出 `results/shared_rows_*_val.csv` 和 `results/shared_rows_val.json`。各流单独预测，统计时按样本与真实实例取交集，禁止跨流按检测行号直接配对。

[见证训练](teacher_plan.md)仅用 clean/train 开发标签，额外监督限完整移动行。与第 3 节的评分链独立。以下显式列出代码默认的 480 次搜索及原记录的联合分支。见证脚本直接调用搜索函数，最后读取第 2 节生成的 `local/离线文件` 做 direct 对照。

它拟合 direct、nearest、assigned、witness 四种对照，输出至 `artifacts/teacher_both/`、`local/离线文件`、`results/teacher_both_*` 和 `results/cv_teacher_both*`。这些权重不参与前述正式评测和部署。

这些检查使用冻结的三份原始 bend 头和相应的前向预测。研究批量对照还依赖完整研究源码与场景清单。[最小离线自检](../deploy/README.md)只用合成帧，可脱离项目运行。完整逐帧核对不读 GT，不要求先运行第 3 至 6 节。

- `deploy.check` 仅支持 clean 的前 1 至 3 场景，输出到终端。全量双输出使用 `deploy.long_check`，固定为 clean/val，默认写 `results/deploy_long_check.json`。
- `deploy.consistent_check` 支持 clean 和 FRONT，按场景核对地图重投影、收缩和轨迹。全量默认写 `results/consistent_stream_<run>_val_150.json`。2 米约束作用于同车同一模式在不同地图输入之间的预测差异。
- 两个落盘入口保护现有文件，可用 `--out results/another_check.json` 指定未占用的新路径。计时只含加载权重后的逐帧调用，输入为已保存的检测行，不含上游模型、文件读取和批量对照。

完整主评测可先核对每个 `results/<tag>_counts.json` 的场景数、帧数、车行数和归档摘要，再核查 val 两份原生表中实际执行核对的 `native_check` 列。空白单元表示该方法未单独调用原始评测器。各阶段使用完整匹配未来、部分未来和原生全流的统计范围不同，尤其不能用 train 校准组的指标推断开发折外结果。已有结果表或中间文件不保证上一次循环完整结束，复用前应检查各方法、三个种子及预期输出是否都齐全。
