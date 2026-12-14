# 冻结轨迹修正的完整官方验证集评估

**FROZEN_REFINEMENT_BENEFIT_NOT_ESTABLISHED_ON_FULL_VAL**

两个普通残差模型都改善了 EPA_macro。平均改善 **+0.00254504**，距预注册下限 +0.003 还差 0.00045496。六项条件中仅均值条件未满足。两类 EPA 均未下降，共同目标距离误差方向一致，冻结任务保持一致，规划结果如下。该判定属于开发筛选，不能据此拒绝零效应或断言没有收益。

[预注册 7fddaa6](https://github.com/WuYanXingege/sparsedrive/commit/7fddaa6e68c11094d544b3c090a8ee82b6e32dfa) · [协议](protocol.md) · [实验凭据](experiment_manifest.json) · [历史结论](research_summary.md)

## 原生整体评分

|模型|车辆 EPA|行人 EPA|EPA_macro|相对 A0|规划 L2 m|obj_col %|obj_box_col %|
|---|---:|---:|---:|---:|---:|---:|---:|
|A0|0.481988|0.401426|0.441707|基准|0.615502|0.670161|0.107986|
|R0|0.482583|0.406021|0.444302|+0.002595|0.615550|0.670161|0.106900|
|R1|0.482680|0.405723|0.444202|+0.002495|0.615460|0.670161|0.109071|

|模型|车辆 minADE m|车辆 minFDE m|车辆 MR|行人 minADE m|行人 minFDE m|行人 MR|
|---|---:|---:|---:|---:|---:|---:|
|A0|0.62276|0.97114|0.13444|0.72869|1.07342|0.14798|
|R0|0.59399|0.94950|0.13505|0.69870|1.04550|0.14091|
|R1|0.59357|0.94985|0.13494|0.69698|1.04536|0.14192|

三次独立评分的检测、跟踪和地图共 118 项返回值完全相同。NDS 0.518877，检测 mAP 0.408331，AMOTA 0.363576，AMOTP 1.264696，IDS 905，地图 mAP 0.565618。检测误差分项和各规划时域见[完整 CSV](metrics_full_val.csv)，其中整体碰撞率以小数存储。

行人 EPA 提高 0.004596 和 0.004298，贡献了主要增量。车辆 EPA 只提高 0.000595 和 0.000692，且车辆 MR 略升。原生 EPA 按置信度匹配，要求中心与终点距离均小于 2 m，取 (轨迹匹配数 − 0.5 × FP) / GT 数。连续距离下降未必跨越计数阈值。原生 car 合并多个车辆类别，也处理不足 12 步的未来。保留解码器中心度重排后 cls_scores 未同步重排的既有问题。见 [decoder](../../../projects/mmdet3d_plugin/models/detection3d/decoder.py) 和 [motion_utils](../../../projects/mmdet3d_plugin/datasets/evaluation/motion/motion_utils.py)。

原始规划候选共享，碰撞重评分令 R0、R1 最终规划分别有 21、15 帧变化。按原生完整未来掩码计入 5,119 帧，报告 1、2、3 秒累计均值的平均。obj_col 记录 GT 框碰撞，obj_box_col 记录剔除 GT 已碰撞时刻后的预测框碰撞。相对 A0，R0 的 L2 增加 0.000048 m，碰撞率下降 0.001085 个百分点，R1 的 L2 减少 0.000043 m，碰撞率上升 0.001085 个百分点。未观察到一致规划收益。

## 共同目标与录制覆盖

[统一匹配结果](paired_forecast_results.json)仅取严格 car 与 pedestrian，未来完整，六模态。车辆 17,131 / 26,271（65.21%），行人 6,562 / 12,535（52.35%），两类各有 18 个录制贡献。每项均为 R 减 A0，单位 m，括号内为按录制重采样 2,000 次的 95% 区间。改善和恶化按逐目标差值统计。

|类别与模型|ΔminADE|ΔminFDE|minADE 改善 / 恶化 %|minFDE 改善 / 恶化 %|
|---|---:|---:|---:|---:|
|车辆 R0|−0.04824 (−0.06233, −0.03534)|−0.03577 (−0.04955, −0.02282)|58.74 / 41.26|55.40 / 44.60|
|车辆 R1|−0.04909 (−0.06341, −0.03629)|−0.03624 (−0.05022, −0.02363)|58.77 / 41.23|55.78 / 44.22|
|行人 R0|−0.02867 (−0.03559, −0.02401)|−0.02248 (−0.03149, −0.01662)|58.82 / 41.18|57.10 / 42.90|
|行人 R1|−0.03272 (−0.04094, −0.02681)|−0.02357 (−0.03505, −0.01573)|60.38 / 39.62|56.86 / 43.14|

共同目标 MR 的车辆差为 +0.00058、+0.00012，区间均跨零。行人差为 −0.00564、−0.00579，区间均低于零。两次比较共享 A0。区间仅反映已匹配观测在不同录制组合下的变化，不覆盖 EPA、漏检目标或训练随机性。

|数据角色|场景|帧|录制|与 T2 录制交集|车辆 ΔminADE R0 / R1|行人 ΔminADE R0 / R1|
|---|---:|---:|---:|---:|---:|---:|
|完整 S2|150|6019|18|0|−0.0482 / −0.0491|−0.0287 / −0.0327|
|D_seen|42|1688|16|0|−0.0587 / −0.0591|−0.0279 / −0.0301|
|D_new_scene|96|3847|15|0|−0.0398 / −0.0411|−0.0283 / −0.0311|
|D_new_log|12|484|2|0|−0.0712 / −0.0708|−0.0316 / −0.0432|

[各组明细](subgroup_results.json)含两类绝对误差、覆盖率、MR、差值及比例。完整 GT 根的原生评分器不能直接按这些角色切分，未计算分组 EPA。D_new_scene 和 D_new_log的 minFDE 也同向改善。前两组录制重叠，新录制组只有两个簇，重采样只会产生三种簇数组合。独立泛化仍缺乏证据。上游可能使用 val 选模。本轮沿用显式 scene_reset，区别于 legacy 路径，不能直接等同作者论文分数。

## 执行与复核

[数据清单](dataset_manifest.json)覆盖全部官方 val，实际按时间排序无交错。推理按场景名与场景内时间读取，评分按 token 还原原生顺序。[共享流审计](shared_forward_audit.json)记录 6,019 次原生头调用、各 6,019 次时序读写、150 次边界初始化和 61 块预测。参数和 buffer 前后一致。三个评分输入重新组装后共享字段 SHA256 均为 a4004bbb4928f43ebea001bfe4195e0d6027dbcd472b0f6acc49baa29e0a9d56。新增训练 0，无新增模型权重。

[下载台账](download_manifest.json)记录 38.240 GiB HTTP 响应体，包含 CAN。42,133 个传感器文件中 11,816 个链接复用，1,694 个取自已有 06 包，28,623 个来自其余九包。十包与历史公开 MD5 表均不符。九个远程对象核对当前 multipart ETag，本地 06 在最终归档时另按 8 MiB 分块核对 460 段 ETag，均一致。十包通过 gzip CRC，记录本地 SHA256，无官方 SHA256 背书。[资源记录](resource_report.json)中 /home 目录占用 12.32 GiB，工作盘剩余 8.88 GiB。未连续记录瞬时磁盘峰值。

本地目录 /home/ee615/pnp_full_validation_v1，仓库内 work_dirs/pnp_full_validation_v1/runs 为链接。保留原有 .venv、CUDA 扩展、权重与数据链接目标。以下命令按执行次序列出，全流程仅用于有同样资产的独立预注册检出目录（不含最终审计文件）与空运行目录，另取最终提交中的 full_archive.py。先建立 acquisition 子目录，保留旧 T2/H1 台账及原始元数据。已有运行可直接从 full_stats 复核，无需重复下载和前向。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/home/ee615/pnp_full_validation_v1
mkdir -p "$root/acquisition"
for step in select tables fetch; do python -m reproduction.full_data "$step" || exit 1; done
python -m reproduction.full_accept download
python -m reproduction.full_data convert
python -m reproduction.full_accept accept
# 核对预注册和模型哈希后，仅全新运行允许一次 infer
python -m reproduction.full_eval infer > "$root/infer.log" 2>&1
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
for arm in A0 R0 R1; do
  mkdir -p "$root/$arm"
  test -f "$root/$arm/metrics.json" || python -m reproduction.full_eval "$arm" > "$root/$arm/score.log" 2>&1 || exit 1
done
python -m reproduction.full_stats paired
python -m reproduction.full_stats native
python -m reproduction.full_archive
```

完整流结束后，评分故障可从已核验分块恢复。已有 shared_forward_audit.json 或 chunks 时入口拒绝重复推理。原生地图评测只将 CPU worker 数限制为 4。未继续训练或搜索。
