# 报告复核

基线为 [d77c26d](https://github.com/WuYanXingege/sparsedrive/commit/d77c26def76280d2f3aea060241245de40aa4c33)。本分支仅归档报告、图表与统计摘要。代码与数据摘要见 [manifest.json](manifest.json)。系统显存为部分时段采样，包含桌面及其他进程。

在本报告目录运行 `sha256sum -c SHA256SUMS` 可校验归档文件。在原实验主机的封存目录运行 `bash run.sh verify` 可独立复算。主机核验已通过，覆盖 3,594 帧、4,383 条严格观测、136 组区间与七个分支的原生整数。

原始数据、权重、冻结快照、完整动作台账、运行代码和逐目标预测保留在实验主机。报告中的源码路径相对于主机运行目录。只凭 GitHub 归档不能重跑模型。
