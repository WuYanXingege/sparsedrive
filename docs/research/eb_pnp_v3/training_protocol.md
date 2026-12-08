# V3 预先固定的 S1 协议

起点为 V2 `3d766a848d97ba139d1476543d113826ccc27977`。训练 S1 含 37 个场景的 1,503 帧，开发验证 S1 含 19 个场景的 765 帧。沿用 V2 的原始 SparseDrive 数据增强、时序采样、AdamW、动态 FP16、原始任务损失和 packed CUDA 正式评测。已有 A/D1/D2 的两个 seed 从其已核验报告读取。 [S1 清单](../eb_pnp_v1/dataset_manifest.json) · [既有结果](../eb_pnp_v2/seed_comparison.md)

依次执行 seed 0 的 F、G 和 seed 1 的 F、G。每次从同一官方 Stage 2 权重初始化，SHA256 为 `a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad`。每次 4,608 microsteps，单卡 microbatch 1，累积 48 步，共 96 次优化器更新。学习率按有效更新计数，8 次 warmup 后沿用 cosine。每 768 步写一次可恢复检查点，保留最近两份。 [F 配置](../../../projects/configs/eb_pnp_v3/f_long.py) · [G 配置](../../../projects/configs/eb_pnp_v3/g_long.py)

前 8 次有效更新两组均采用完整候选残差学习反馈。之后 F 继续采用完整候选残差，G 采用 `sigmoid(预测效用)` 控制最后一次检测细化前的候选残差。标量头学习固定无反馈匹配下的局部检测损失差除以 0.01，温度固定为 1。局部 SmoothL1 的 beta 为 1，系数为 0.1。候选非空且监督有效时分别平均匹配前景和分类背景，再对有效组均值取平均。训练读取视图由 seed 和 microstep 决定，沿用 V2 七种条件及其采样权重。验证集不参与拟合或选参。

## 信号核验与停止判据

使用训练场景和独立工程检查点，核验真实候选残差、固定赋值的局部原生损失差、辅助头反向和有限更新。方向指标以原始损失单位 `|U|>10⁻⁵` 区分有益和有害，单独统计近零查询。要求至少两个训练场景各观察到可重复的正负方向，且相同输入、相同候选的重复计算保持方向一致。持续缺少非零候选或有效的双向监督时停止并记录证据。工程检查预算不计入正式模型，正式权重均重新初始化。

首次工程短跑使用单独的 144 步、1 次有效更新的候选预热以及 2 次效用更新。按数据原顺序取两个训练场景、每场景前 8 帧。每个场景要求超过方向阈值的查询占可用查询至少 1%，并出现两个方向。如果短预热未产生足够残差，先按正式协议的 8 次候选更新重新检查，然后应用停止判据。

正式机制回放沿用 V2 的 152 帧清单与 0.5、1.5、3、6 m 冲突、缺证据、缺证据加 6 m 错历史等条件。匹配覆盖、候选身份与 GT 配对量、实际反馈、局部效用及递归检测／轨迹误差分别报告，按场景 bootstrap。综合判断以两个 seed 的有害和有益反馈使用、原生指标、行人预测及干净性能共同为依据。如果主要收益跨 seed 反向或无法归因于 CTUF，封存结果并标注 `TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED`。

## 复跑与断点恢复

四次训练采用的模型、训练配置和运行脚本均固定在 `747cbbc913b75ad0f76df2fd82e552776c55ef69`。各次启动时的仓库提交另记于实验清单；其间的提交发布了工程记录和首轮评分。可用 `git diff 747cbbc 04d3416 -- projects reproduction/run_eb_pnp_v3.sh reproduction/eb_pnp_v3_mechanisms.py` 核验训练及回放实现相同。

从 SparseDrive 根目录执行以下命令。每个 train 使用独立目录，infer 先写预测与校验值，score 再调用原始指标实现。

```bash
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
for seed in 0 1; do
  export EB_PNP_SEED="$seed"
  study="work_dirs/eb_pnp_v3/seed$seed"
  for model in f g; do
    run="$study/${model}_long"
    bash reproduction/run_eb_pnp_v3.sh train "$model" "$run"
    bash reproduction/run_eb_pnp_v3.sh infer "$model" "$run"
    bash reproduction/run_eb_pnp_v3.sh score "$model" "$run"
  done
  .venv/bin/python -m reproduction.eb_pnp_v3_mechanisms --study "$study" --out "$study" --seed "$seed"
done
.venv/bin/python -m reproduction.collect_eb_pnp_v3
```

运行中的优化器更新和跳步记录可用 `rg 'AMP micro_iter=' "$run"/train-*.log | tail` 检查。中断后使用原 seed、模型和目录，将已有检查点传给 `bash reproduction/run_eb_pnp_v3.sh train "$model" "$run" --resume-from "$run/iter_3840.pth"`。恢复后按真实 trace 比对完整采样顺序；实际路径和学习率的一致性决定恢复运行能否纳入同预算结论。
