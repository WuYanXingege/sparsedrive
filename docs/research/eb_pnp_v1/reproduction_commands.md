# 复现命令

从 SparseDrive 仓库根目录执行。运行前根据 [原工程复现报告](../../../REPRODUCTION_REPORT.md) 准备 RTX 5070 Ti 环境与官方权重。S0、S1 数据路径和校验方式见 [数据与存储审计](dataset_storage_report.md)。每次只启动一个 GPU 工作负载。

```bash
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=work_dirs/eb_pnp_v1
mkdir -p "$study/engineering" "$MPLCONFIGDIR"

.venv/bin/python -m reproduction.check_eb_pnp_evidence --device cuda
.venv/bin/python -m reproduction.check_eb_pnp_memory --out "$study/engineering/belief_memory_synthetic.json"
.venv/bin/python -m reproduction.check_eb_pnp --aggregation grid_sample --repeat-native \
  --out "$study/engineering/engineering_validation.json"
bash reproduction/run_eb_pnp.sh train d "$study/d_short"
d_checkpoint="$study/d_short/iter_96.pth"
d_sha=$(sha256sum "$d_checkpoint" | cut -d ' ' -f1)
.venv/bin/python -m reproduction.check_eb_pnp_gradients \
  --checkpoint "$d_checkpoint" --checkpoint-sha256 "$d_sha" \
  --out "$study/engineering/gradient_report.json"
bash reproduction/run_eb_pnp.sh train d "$study/d_resume" --resume-from "$study/d_short/iter_48.pth"
bash reproduction/run_eb_pnp.sh train a "$study/a_dev"

a_checkpoint="$study/a_dev/iter_96.pth"
a_sha=$(sha256sum "$a_checkpoint" | cut -d ' ' -f1)
bash reproduction/run_eb_pnp.sh eval a "$study/s0_eval_a" "$a_checkpoint" --trusted-checkpoint-sha256 "$a_sha"
bash reproduction/run_eb_pnp.sh eval d "$study/s0_eval_d" "$d_checkpoint" --trusted-checkpoint-sha256 "$d_sha"
bash reproduction/run_eb_pnp_study.sh mechanisms-s0 "$study"
```

原生 packed CUDA 自重复诊断也使用相同帧和权重。诊断在保存 JSON 后以退出码 1 表示比较超出当前容差，本机已实测这一结果。

```bash
.venv/bin/python -m reproduction.check_eb_pnp --aggregation cuda_ext --repeat-native \
  --out "$study/engineering/engineering_validation_cuda_ext_repeat.json"
```

S1 从已生成并验收的固定清单运行。评测为每个实验创建独立目录。临时失败后使用新的评测工作目录保留初次日志，或者通过 `scripts/eval_nuscenes_keyframe_subset.py` 单独评测。

```bash
for variant in a d b c e; do
  bash reproduction/run_eb_pnp_study.sh train-s1 "$study" "$variant"
done
for variant in a d b c e; do
  bash reproduction/run_eb_pnp_study.sh eval-s1 "$study" "$variant"
done
bash reproduction/run_eb_pnp_study.sh mechanisms-s1 "$study"
bash reproduction/run_eb_pnp_study.sh strata-s1 "$study"
bash reproduction/run_eb_pnp_wrong_modes.sh "$study"
.venv/bin/python -m reproduction.check_eb_pnp_low_confidence --study "$study"
```

本机扩展子集将 `eval-s1` 拆成 GPU 上的 `infer-s1` 和 CPU 上的 `score-s1`，并在下一组训练期间完成上一组评分。两个步骤核对相同 checkpoint、配置、数据划分、样本令牌和预测文件 SHA256。评分沿用原 SparseDrive 代码。地图评分的多进程数据加载需要可用的本地 Unix socket，所以本机在允许该能力的进程环境中评分。

```bash
.venv/bin/python -m reproduction.collect_eb_pnp_study --work-dir "$study" \
  --output docs/research/eb_pnp_v1 --source-commit 6a0efdb2daddfe6af5b6b47c26795d60c95f8c23 \
  --s1-belief-training-commit 8dfba0bb3ddb91e3a2e8c35b3b0d97fe16f29282 \
  --mechanism-commit S0 331f0a28cad8e5da0e6e04339de7c88fea96c598 \
  --mechanism-commit S1 8923a3908c12730d1376ff7dffbb63ff37a0b6a1
```

训练目录包含已解析配置、带时间戳的文本与 JSON 日志、参数更新审计及可恢复检查点。检查训练是否调完规定的预算，检索 `AMP micro_iter`、`Temporal audit` 和 `Benchmark warmup`。检查点文件的存在只表明有可加载状态。评测目录还包含原始预测、指标、数据凭证和独立日志。参数文件和原始数据留在本机。
