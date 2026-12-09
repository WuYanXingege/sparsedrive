# 固定训练与判定协议

实验起点为 V3 `014c3c8bc61585d8a6e0dc5ae90e54df3070087d`。S1 复用 37 个训练场景、1,503 帧及 19 个开发验证场景、765 帧，沿用既定采样、增强、原生 packed CUDA、六个运动模式、12 步未来时域和原生评测器。独立场景清点在本次正式训练前完成。 [数据清单](../eb_pnp_v1/dataset_manifest.json) · [额外场景核验](holdout_inventory.json)

| Seed | 单卡顺序 | 每次起点 | 每组预算 |
| --- | --- | --- | --- |
| 0 | A → J_uni → J_bi | 官方 SparseDrive-S Stage 2 | 18,432 microsteps |
| 1 | A → J_bi → J_uni | 同一官方权重 | 18,432 microsteps |

每次重新初始化，官方权重 SHA256 为 `a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad`。训练器核对全部原生参数，新增参数仅允许位于 `head.joint_refinement.`。初始化按组件输出实际加载数、缺失和多余键。单卡 microbatch 为 1，累积 48 次，目标为 384 次有效 AdamW 更新。学习率沿用 A 的参数分组、backbone 倍率、梯度裁剪与原生余弦形式，前 32 次有效更新 warmup，调度长度为 384 次更新。FP16 初始 scale 为 1,536，按实际 optimizer step 记录成功数和跳步。单组预算始终在第 18,432 个微步结束。 [公共配置](../../../projects/configs/pnp_joint_refinement/common.py)

两种 J 模型新增同样的特征投影和单层当前／未来细化块。每个对象上的 6 个运动模式读取相同的 12 个未来 token。两个输出残差投影初始为零。每次更新同时优化全部原生任务和 0.25 倍粗预测损失。J_uni 与 J_bi 仅由 current token 对 future token 的读取掩码区分。工程短跑单独训练 J_bi 192 步、4 次更新，正式训练从官方权重重启。 [模型与先例](architecture.md)

工程短跑发现 MMCV 的保存器会将布尔 attention mask 一并序列化。正式提交将掩码注册为持久缓冲区，使加载端显式匹配该键。掩码值、梯度、参数集合和模型计算保持一致，同一工程检查点已严格重载。 [工程报告](engineering_report.json)

最终权重用于全部评分。每 4,608 步保存一次含模型、优化器、AMP、成功更新计数、采样进度和随机状态的检查点，保留最近两份。恢复时，调度由保存的成功更新数重建。原生恢复将数据指针前移到下一个完整序列组，清空时序缓存，重建数据 worker 和预取状态。只要发生恢复，就登记事件及实际交付的样本哈希，评估其对同预算比较的影响。

## 开发筛选判据

按 seed 分别计算 EPA_macro = (车辆 EPA + 行人 EPA) / 2。对于 J_bi−J_uni，两次 EPA_macro 差均须大于 0，算术平均至少 +0.005；每个 seed 的 NDS、车辆 EPA、行人 EPA 差均须至少 −0.005。还要求信息流验证通过，并核验参数、数据与实际预算可比。通过记为 `STRUCTURAL_EFFECT_SUPPORTED_ON_S1`，其余记为 `STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED`。同样的数值判据独立应用于 J_bi−A。两项都通过才记为 `JOINT_MODEL_BENEFIT_SUPPORTED_ON_S1`。J_uni−A 单独列出。两个 seed 共用开发集，阈值是本轮开发筛选线。

共同 GT 分析用同帧同类匹配，车辆、行人分别计算 J_bi−J_uni 和 J_bi−A 的 minADE、minFDE 与场景配对 bootstrap 区间。报告同时给出共同数量和覆盖分母。检测、跟踪、规划、地图的总体指标来自原生评测器。

## 执行、检查和恢复

从仓库根目录运行。套件按表内顺序选择配置，保存每次启动的 Git 提交、训练日志、样本序列、最终预测、原始评分和耗时。

```bash
bash reproduction/run_pnp_joint_suite.sh
tail -f work_dirs/pnp_joint_refinement_v1/suite.log
rg 'AMP micro_iter=' work_dirs/pnp_joint_refinement_v1/seed0/a_long/train-*.log | tail
```

中断后重新执行相同套件，在最近保存的本轮检查点继续。直接恢复单组的命令示例如下。

```bash
JOINT_SEED=1 bash reproduction/run_pnp_joint_refinement.sh train uni \
  work_dirs/pnp_joint_refinement_v1/seed1/uni_long --resume-from \
  work_dirs/pnp_joint_refinement_v1/seed1/uni_long/iter_13824.pth
```

GPU 训练记录稳态帧率、allocated/reserved 峰值与设备实际占用采样。推理计时从遍历 765 帧开始，直至最后一帧模型输出，起止均做 GPU 同步，包含数据加载和原生解码。另存完整推理命令的耗时。开始时测得单份可恢复权重约 0.97 GiB，以六组各两份、推理与评分文件、独立短跑权重和暂存空间估算，新增峰值约 17.5 GiB。 [起始资源实测](hardware_start.json)
