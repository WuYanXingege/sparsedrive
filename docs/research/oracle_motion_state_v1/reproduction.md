# 复核与重放

根目录为 SparseDrive。固定起点 f4ee2f35497253b0ca0a708e078ef76e495b70fc，正式训练前已推送 c71216e55390d5bb2bc4147980ec751040336d85。用最终提交取得后续评分与统计代码。复用项目 .venv、packed CUDA、原 assets 相对路径、T2 和 /home/ee615/pnp_full_validation_v1。权重按 [原清单](../pnp_full_validation_v1/frozen_models.json) 校验，零新增数据或权重下载。实验根 /home/ee615/oracle_motion_state_v1，仓库内 work_dirs/oracle_motion_state_v1/runs 指向它。

以下为本次顺序。全新复现应使用隔离工作区和空的同路径挂载，保护已有结果。现有结果可只查表；不在现有目录重复启动推理。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 MPLCONFIGDIR=/tmp/omsia_mpl
r=/home/ee615/oracle_motion_state_v1
mkdir -p "$r"
python -m reproduction.omsia_monitor $$ >>"$r/monitor.log" 2>&1 &
python -u -m reproduction.omsia_train --smoke >>"$r/smoke.log" 2>&1
python -u -m reproduction.omsia_train --smoke >>"$r/smoke.log" 2>&1
for s in 0 1; do
  python -u -m reproduction.omsia_train --seed "$s" >>"$r/train$s.log" 2>&1 || exit 1
done
python -u -m reproduction.omsia_eval >"$r/infer.log" 2>&1
CUDA_VISIBLE_DEVICES='' python -u -m reproduction.omsia_score >"$r/score.log" 2>&1
python -m reproduction.omsia_collect >"$r/collect.log" 2>&1
python -m reproduction.omsia_stats
python -u -m reproduction.omsia_intervene >"$r/inter.log" 2>&1
CUDA_VISIBLE_DEVICES='' python -u -m reproduction.omsia_score intervene >"$r/inter_score.log" 2>&1
python -m reproduction.omsia_analysis
python -m reproduction.omsia_transitions
python -m reproduction.omsia_coverage
python -m reproduction.omsia_tables
python -m reproduction.omsia_figures
python -m reproduction.omsia_archive
```

检查用 `tail -n 5 "$r/inter_score.log"`、`cat "$r/seed0/latest.json"` 与 `df -h . "$r"`。训练意外中断可用原 seed 命令从 latest 恢复，校验八份摘要、优化器、AMP、随机数和调度，跳至下一采样组；可能改变后续样本，因此不能称为逐位相同。此次正式运行无恢复。共享推理要求空 chunks 和无前向凭据，不支持半途接续。评分重新执行时校验已有结果的预测摘要，A0 再核对一次，未完成项接续。归档脚本按本次正式无中断日志和启动容量设计。系统采样器随父进程结束。所有大缓存留本地。
