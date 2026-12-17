# 本机复现

基点 4700e215fdd4221cf17b770cb5937678e40a1d5d。预注册 8f29b637ce603c46dfb6e34a097dd898671b0b59，protocol.md 逐字保存指令。未发现配套工具包，代码按协议独立实现。只在新工作树运行。依赖现有同级 SparseDrive、reproduction_assets 与已登记的 /home/ee615 历史资产。环境 Python 3.10、PyTorch 2.8 cu128、CUDA 12.8、RTX 5070 Ti。以下为干净工作树建立链接的命令，已存在时核验后复用。不要删除同名资产。

```bash
r=/home/ee615/pnp_dynamic_motion_v1
mkdir -p "$r/lib" ckpt data
ln -s ../SparseDrive/.venv .
ln -s ../../SparseDrive/ckpt/sparsedrive_stage2.pth ckpt/
ln -s ../../SparseDrive/data/kmeans_eval data/
cp -n /home/ee615/pnp_memory_write_audit_v1/lib/*.so "$r/lib/"
ln -s "$r"/lib/*.so projects/mmdet3d_plugin/ops/
export TMPDIR="$r" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=reproduction/pnp_dynamic_motion_v1
.venv/bin/python "$p/register.py"
.venv/bin/python "$p/monitor.py" $$ >> "$r/monitor.log" 2>&1 &
.venv/bin/python -u -m reproduction.pnp_dynamic_motion_v1 run
```

重建时在独立输出工作树运行，预注册文件与固定资产必须保留。既有科学结果、日志和本地验收回执应成套保管。阶段入口依次为 preflight、historical、check、export、support、baseline、smoke、fit、oof（含 intervene）、score、decide、replicate、internal、report、verify、checks。分阶段可用同一入口将 run 换为阶段名。本次实际按阶段串行调用，部分阶段由 python -c 调用同名函数。监控以十秒为间隔，可能漏过瞬时峰值。按场景分片哈希和匹配的协议跳过已完成导出。正式任务每 60 次成功更新存模型、AdamW、步号、下一学习率、完整顺序和随机状态。中断从最近原子保存的成功更新继续。阶段脚本不自动添加未触发的种子或 C 任务。

首次工程检查于首帧遇到旧 indices 的 CPU/CUDA 比较错误，改用 CPU 解码副本并重新开始，未影响正式流。旧导出器附带历史磁盘阈值，首次实际运行时有充足空间，归档入口内联相同 D 数据装配以移除该阈值。元数据补充 scene_token 和秒时间戳供 QueueReader 验证。两个检查场景与正式 A0 重放核心字段的摘要完全相同。原生 A0 格式化、过滤和行定位执行一次，随后仅替换各模型的轨迹数组。每个头与错配变体均单独评分。全量指标与逐录制整数回放两条路径核对。D 和 C 均属开发数据，val 只用于核对已有历史结果和划分。

见 cache_schema.md 核对字段。未上传逐行输出、原始特征、日志、训练参数和 nuScenes 数据。
