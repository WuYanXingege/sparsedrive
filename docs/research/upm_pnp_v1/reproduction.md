# 复核与恢复

仓库根为 SparseDrive。模型与训练前提由 [预注册](https://github.com/WuYanXingege/sparsedrive/commit/84817c467a9aad3a8756b2d87bb195fcb08ebd88) 固定。复用先前 T2、GDC 和完整 val 本地资产。目录 /home/ee615/upm_pnp_v1 保留运行数据，work_dirs/upm_pnp_v1/runs 是便捷链接。旧目录 /home/ee615/pnp_full_validation_v1 仍需保留。

## 已有结果的离线复核

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
r=/home/ee615/upm_pnp_v1
python -m reproduction.upm_stats
python -m reproduction.upm_archive
```

首条统计命令读取 cohort.npz 和本轮逐组评分，不触发推理。归档命令核对模型、检查点、预注册和判定，并按当前空间重新生成资源快照。只读核查可直接查看 experiment_manifest.json。各预测块在 shared_forward_audit.json 中按帧段和模型登记摘要。上述命令会重新生成报告数据，保存历史快照时应使用独立检出目录。

## 原执行次序

仅用于全新独立运行环境，先隔离已归档的实验输出和审计 JSON。不要覆盖本次运行。使用上面的环境变量。正式训练前须核对预注册、先验哈希及数据来源。

```bash
set -e
mkdir -p "$r"
python -m reproduction.upm_train --pilot
python -m reproduction.upm_epa > "$r/epa.log" 2>&1
python -m reproduction.upm_collect bins
python -m reproduction.upm_collect history
python -m reproduction.upm_train --smoke
python -m reproduction.upm_train --smoke
for s in 0 1; do
  python -u -m reproduction.upm_train --seed "$s" >> "$r/train$s.log" 2>&1
done
python -u -m reproduction.upm_eval infer > "$r/infer.log" 2>&1
export CUDA_VISIBLE_DEVICES=''
python -u -m reproduction.upm_eval motion > "$r/motion.log" 2>&1
python -u -m reproduction.upm_collect cohort > "$r/collect.log" 2>&1
for a in A0 R0 R1 D0 F0 U0 D1 F1 U1; do
  mkdir -p "$r/$a"
  test -f "$r/$a/metrics.json" || python -u -m reproduction.upm_eval "$a" > "$r/$a/score.log" 2>&1
done
python -m reproduction.upm_stats
python -m reproduction.upm_archive
```

实际执行时历史旁路、部分评分和统计并行。训练及评分各长任务的父 shell 内先以后台方式运行下列采样命令，为资源归档生成 resources.jsonl。监控进程在该父 shell 退出后结束。

```bash
python -m reproduction.upm_monitor $$ >> "$r/monitor.log" 2>&1 &
tail -n 2 "$r/seed0"/loss-*.jsonl
cat "$r/seed0/latest.json"
df -h . "$r"
```

中断训练时重用相同 seed 命令，先校验 latest.json 的三份摘要，从共同步数的下一采样组恢复。已完成组自动返回。若真有跨段续训，归档统计需先按实际恢复步合并对应 trace 和 loss 日志，本轮正式训练均为单段。推理入口遇到 chunks 或审计文件会拒绝重跑。已有完整分块时评分按缺失组恢复即可。未经验证的残缺前向不可拼接。
