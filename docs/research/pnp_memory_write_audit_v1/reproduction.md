# 复现与字段

基点 be62d35458482406ec08d97b309ceee9546a7a07，预注册 c18dcad0c115005cb72816a05dd2303013cd858b。使用本分支独立 worktree Memory，复用相邻 SparseDrive 的 .venv、ckpt/sparsedrive_stage2.pth、data/kmeans_eval 软链。单卡 RTX 5070 Ti，驱动 570.133.07，PyTorch 2.8 cu128，Python 3.10，主机约 31.24 GiB。T2 和 GT 路径由 pnp_expanded_training_v1/dataset_manifest.json、facs_pnp_v1_1/experiment_manifest.json 固定。只使用 train 和 cal 元数据，val 不在本轮数据内。

从空的本轮输出目录重建时执行以下命令。保留现有文件时按场景跳过，native_score 按已记录组跳过，切勿在不同协议下混用目录。可用 python -m reproduction.memory_monitor $$ 在对应作业 shell 后台每 10 秒采样，/usr/bin/time -v 记录墙钟。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
r=/home/ee615/pnp_memory_write_audit_v1
mkdir -p "$r"
py=$PWD/.venv/bin/python
(cd projects/mmdet3d_plugin/ops && CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 "$py" setup.py build_ext --build-temp "$r/build" --build-lib "$r/lib" && ln -s "$r"/lib/*.so .)
"$py" -m reproduction.memory_write check
"$py" -m reproduction.memory_write main
"$py" -c 'from reproduction.memory_results import seal; seal()'
"$py" -m reproduction.memory_write single
"$py" -c 'from reproduction.memory_results import *; verify(); native_score(); analyze(); report(); extra(); frame_cases(); figures(); assets()'
```

初验出现 CPU/CUDA 比较设备错误，统一在 CPU 比较。原 packed CUDA 前向 atomicAdd 重放没有通过逐值检查，改成每个输出通道按固定顺序累加，保留采样和权重公式，重新编译后从首场景重新验收，全 D 均使用新实现。浮点舍入可与旧运行不同。verify 初次对包含 val 的 250 场景总清单查 T2 表触发 KeyError，按既定角色过滤为 100 场景，未变动实验样本。

文件名前缀 train 表示 D。场景分片为协议签名、逐帧 (audit, outs)、资源。t 为 token，time 微秒，a 含框和速度，c 原类，p/q/s 依次为分类、质量、乘积，hist 是比较前衰减量。stats 为写入行、置换前驱、原范数/新范数/改变量/余弦/层归一化差。intervention_strength 这些值为和，除以 n 得均值。缺组沿用 A。single 的 H/E 后缀为行号。analysis.pkl 留本机，含按录制计数、漏斗、单行记录、阈值资料与案例。

single_step_metrics 中 new/lost 相对 A，strict 是连续空间支撑，short 表示不足四帧，far_dense 是 ≥30m 车辆或 2m 内另有同类 GT 的行人，near_sparse 取补集。dADE、dFDE、dMR 为共同目标差之和，除以 common。paired_ci 中 H 与 FP 为归一化贡献，equal 为各帧同类取较小输出数后重新匹配的 EPA 差。controls 在分数 ≥0.2 的可达前缀内取最接近 A 的 FP，同分不拆，gap 保留余差。trigger 与 single_row_effects 用 A 减干预误差，正值改善。free 是自由中心匹配，fixed/source 要求同一 A 行或来源槽两边都经过筛选且接近 GT。日志级重复抽样使用同一权重矩阵，零分母记缺失。各臂共同目标集合可能不同，二者对 A 的误差变化之差不等于共同配对误差。
