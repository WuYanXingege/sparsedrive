# 配置与复核

从 37074e465bafbbb8e55dcff1c660f71fd583a2ed 建立研究分支，正式训练前提交 [8c1d78d](https://github.com/WuYanXingege/sparsedrive/commit/8c1d78d2b24ba80ff8482c5d055824341205c1cd)。使用本分支最终代码复现。复用项目 .venv 和 packed CUDA，训练配置 [T2](../../../projects/configs/pnp_expanded_training/train.py)，评测配置 [完整 val](../pnp_full_validation_v1/resolved_config.py)，冻结权重 [A0/R](../pnp_full_validation_v1/frozen_models.json)。具体配置与数据摘要见 [清单](experiment_manifest.json)。

以下以隔离工作区和空的同名运行目录为前提。原运行保留在 /home/ee615/forecast_guided_detection_v1，已存在时直接读取报告。每个 seed 共用批次和随机增强，训练只移除冻结前向未用的点云、深度、地图和自车监督准备。完整集按原场景清单顺序推理，再按 token 映射到原生数据集顺序评分。

```bash
set -e
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
r=/home/ee615/forecast_guided_detection_v1
mkdir -p "$r"
python -m reproduction.fgd_monitor $$ >>"$r/monitor.log" 2>&1 &
for pass in 1 2; do python -u -m reproduction.fgd_train --smoke >>"$r/smoke.log" 2>&1; done
for s in 0 1; do python -u -m reproduction.fgd_train --seed "$s" >>"$r/train$s.log" 2>&1; done
python -u -m reproduction.fgd_eval >>"$r/infer.log" 2>&1
export CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=/tmp/fgd_mpl
python -u -m reproduction.fgd_jobs track det plan map >>"$r/native.log" 2>&1
python -u -m reproduction.fgd_motion >>"$r/motion.log" 2>&1
python -u -m reproduction.fgd_audit motion candidate >>"$r/audit.log" 2>&1
python -u -m reproduction.fgd_ledger >>"$r/ledger.log" 2>&1
python -m reproduction.fgd_results summarize evaluate_events finish
python -m reproduction.fgd_archive
```

本次将不同任务的 CPU 评分部分并行，以上串行写法更省内存。原生检测按类及距离阈值、跟踪按类调度原 devkit accumulate，再交回原聚合函数。复用结果前检查输入字段哈希。规划重算四份，地图一份，检测和跟踪各九份。运动评分提前移除低于同一格式化阈值的行，保留剩余顺序，原生格式化、类别映射、过滤、evaluate 和两阶段重放逐类核对。A0 阈值曲线另保留 ≥0.025 的诊断流，使用全局置信度前缀；等 FP 取不超预算的最长前缀，等输出取同数前缀。均在类别内做离线比较，无部署阈值选择。

检查进度用 `tail -n 4 "$r/train1.log"`、`tail -n 4 "$r/infer.log"`、`df -h . "$r"`。训练恢复重发相同 seed 命令，验证 latest 中四份权重与状态，从下一采样组起步。正式训练没有中断。整流推理保护现存分块，失败后不覆盖。第一次在加载检查点摘要时修复字符串与 Path 类型，第二次在首个分块之前遇到历史帧没有 s≥0.05 的行，修复为跳过空来源，保持协议的无源回退。均未进入评分。完整流只成功一次。

本地结果按任务存放，跟踪与检测目录各有 result.json，运动为 *.motion.json、*.filtered.pkl，GT 事件以真实 sample_annotation token 索引，保存在 *.events.pkl。录制贡献见 log_counts.csv。归档脚本校验本次无中断日志、训练终点、模型及所有分块 SHA。分块摘要在 forward.json 中。采样器随父进程结束，资源报告采用本机启动值和任务期间 30 秒样本，非连续峰值。
