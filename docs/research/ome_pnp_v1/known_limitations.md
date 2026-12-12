# 解释边界和本地复查

## 能回答的范围

C 与 O 的差异只在可用历史位置来源上。当前检测特征、原生模式 query 与队列有效性已携带历史信息。即使 O 未通过筛选，也不能推出历史观测对自动驾驶预测普遍无用。原生时序网络可能已利用这些信息，短窗差分也会放大检测噪声。本轮不能区分这些原因。预测 ID 有效且唯一无法保证关联正确。

S1 含 19 个场景、765 帧、3 个录制。H1 含 19 个场景、761 帧、10 个录制，已参与方向选择，角色为 previously evaluated holdout。重复观测不能当作独立录制。S1 的 3 个录制使重采样区间尤其受限。两种子只能描述本次结果。对共同目标误差的录制级重采样不覆盖训练随机性或整体 EPA 的不确定性。共同目标只取当前匹配且未来完整的行，EPA 仍由原生评分器对全子集计算。

同一流内共享 A0 及其缓存，跨流 packed CUDA 的浮点结果可有差异。训练时 C、O 共享的是同一冻结 R 的预测，跨种子依赖不同 R 权重。无法将跨种子差异单独归因于新增模块的初始化。固定 O 替换几何只回答当帧输出对这一输入的依赖程度，不能替代独立训练的 C。规划使用原生导航指令，可能因重评分导致最终选中轨迹跳变。

## 文件与复查

实验从仓库根目录执行，沿用已有环境、CUDA 扩展、官方 A0、GDC 终点、T2 数据、S1/H1 已冻结的 metadata、infos、原生配置和场景顺序。正式比较全部取自本轮。下列命令按依赖排序，已完成的训练与评测由成功标记保护。只核算统计时执行末行即可，无需重新运行网络。首次训练前需创建本轮目录。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=.build/matplotlib
mkdir -p work_dirs/ome_pnp_v1
.venv/bin/python -u -m reproduction.ome_train --smoke
.venv/bin/python -u -m reproduction.ome_suite
.venv/bin/python -u -m reproduction.ome_eval
.venv/bin/python -u -m reproduction.ome_report
```

本机使用独立用户服务执行短跑、训练和串行评测，工程监测由 `reproduction.ome_watch` 单独运行，写入 `work_dirs/ome_pnp_v1/stop.monitor` 后退出。工作盘初值取本轮启动检查，随后每 5 秒采样。采样无法捕捉全部瞬时波动，临时盘目录记录也不代表设备瞬时峰值。监测时可查看 `train0.log`、`train1.log`、`evaluation.log` 与 `volume.json`。

轻量终点为 `work_dirs/ome_pnp_v1/seed{0,1}/{C,O}-20160.pth`，仅含新增模块、优化器、AMP、调度、随机状态、采样进度和冻结权重引用。加载顺序为 A0、相应种子的 R、再严格加载 C 和 O。训练入口可读取 latest.json，在新组边界重建缓存与预取，避免跨组泄漏。恢复不保证逐位一致，本轮两个种子均从头连续完成。

四个流目录命名为 `seed{0,1}_{S1,H1}`，含每帧时间戳及顺序、场景边界、原生指标与日志、共同目标 matched.npz、统计及摘要。完整预测和大型中间评分文件仅暂存于另一块磁盘。完成同流校验并登记 SHA256 后清理。历史资产保持原样。若评分阶段中断，先核验该阶段日志及临时目录，避免无意重复整条原生前向。当前报告可依据留存的紧凑行复核全部共同目标统计，完整原生重新评分需要重新生成预测。
