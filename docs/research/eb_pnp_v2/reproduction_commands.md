# 复跑入口

从固定 V1 提交的本地兼容工程建立 `research/eb-pnp-v2` 后，复用现有 `.venv`、官方 Stage 2 和 S1 资产。配置中的原始数据目录相对于 SparseDrive 仓库根目录。以下命令从仓库根目录执行，每次运行一个使用 GPU 的入口。

```bash
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=work_dirs/eb_pnp_v2
mkdir -p "$study/engineering"

.venv/bin/python -m reproduction.check_eb_pnp_orbu --out "$study/engineering/orbu_cpu.json"
.venv/bin/python -m reproduction.check_eb_pnp --aggregation grid_sample --repeat-native \
  --a-config projects/configs/eb_pnp_v2/a_long.py --d-config projects/configs/eb_pnp_v2/d2_long.py \
  --out "$study/engineering/real_frames_grid.json"
bash reproduction/run_eb_pnp_v2.sh train d2 "$study/d2_preflight" \
  --cfg-options runner.max_iters=96 lr_config.warmup_iters=2 checkpoint_config.interval=96 checkpoint_config.max_keep_ckpts=1

for variant in a d1 d2; do
  bash reproduction/run_eb_pnp_v2.sh train "$variant" "$study/${variant}_long"
done
for variant in a d1 d2; do
  bash reproduction/run_eb_pnp_v2.sh infer "$variant" "$study/${variant}_long"
  bash reproduction/run_eb_pnp_v2.sh score "$variant" "$study/${variant}_long"
done
```

一次 96 步预检验证 ORBU 可反向和更新新增权重。三组长训独立从同一官方权重开始。评分读入经哈希核对的保存预测，并调用原始 SparseDrive 指标实现。本机可将 CPU 评分与后续 GPU 推理重叠。

```bash
.venv/bin/python -m reproduction.eb_pnp_v2_forecast --study "$study" --out "$study/forecast_cohorts.json"
.venv/bin/python -m reproduction.eb_pnp_v2_mechanisms --study "$study" --out "$study"
.venv/bin/python -m reproduction.collect_eb_pnp_v2 --study "$study" --output docs/research/eb_pnp_v2
```

独立训练复核沿用三组完整预算。在独立目录中设置 `EB_PNP_SEED=1`，然后依照上面的顺序执行 train、infer、score、预测覆盖分析和机制回放。机制回放的干预样本与随机种子保持固定。最终将该次汇总单独写入 `seed1`。

```bash
export EB_PNP_SEED=1
study=work_dirs/eb_pnp_v2/seed1
# 依次执行上面的 train、infer、score 和两条分析命令。
.venv/bin/python -m reproduction.collect_eb_pnp_v2 --seed 1 --study "$study" --output docs/research/eb_pnp_v2/seed1
.venv/bin/python -m reproduction.compare_eb_pnp_v2_seeds
```

留出集清单使用原 V1 元数据，遍历 `scene.json` 和 `sample.json`，比对每个未用合法 val 场景与 S1 场景的录制编号和时间区间。对应的原始核查结果保存在实验目录中的 `holdout_inventory.json`。

断点用同一配置和 seed 的 `--resume-from <检查点>`。V1 恢复语义从下一时序组继续并重建历史缓存。若发生恢复，以实际 `sample_trace.jsonl` 比对三组顺序。汇总以日志、优化器记录和预测哈希核查对照，并登记训练、推理、评分日志和最终权重的 SHA256。
