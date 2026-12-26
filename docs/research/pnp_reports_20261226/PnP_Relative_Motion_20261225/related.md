# 相邻工作和主张界线

2026 年 12 月 25 日定向核查。重点是能改变对照设计的研究。当前环境没有挂载 academic-search 的 search_papers 接口，使用可用的论文检索与网页检索核对 arXiv、会议页面及官方开发工具，以论文标题和作者去重。检索词包括路径与速度分解、空间采样、曲线对齐、时间扭曲、分支预测、多候选监督及获胜者分配。以下为直接相关的代表性来源，范围不足以确认全球首创。

| 工作 | 与当前设计的交集 | 对本轮的要求 |
|---|---|---|
| [Li 等，Planning-inspired Hierarchical Trajectory Prediction，2023](https://arxiv.org/abs/2304.11295) | 固定距离路径候选和速度意图的层次分解 | 路径与速度分离本身已有先例，必须单独检验监督机制 |
| [Afshar 等，PBP，2023](https://arxiv.org/abs/2309.03750) | 先给地图参考路径建模，再进行路径条件轨迹预测 | 单看平均误差不足，补充越出可行驶区域率 |
| [Wu 等，AlignDrive，2026，文中训练设置](https://arxiv.org/html/2601.01762v3) | 自车规划任务中以固定空间间距采样路径真值，并监督纵向位移 | 固定距离的监督已有相关用法。本轮要检验其他车辆的六条候选该如何共享早期监督 |
| [Xu 等，Annealed Winner-Takes-All for Motion Forecasting，2024](https://arxiv.org/abs/2409.11172) | 通过退火式候选分配处理多选学习 | 软分配并非独有。full 与 prefix 只改变分配采用的时间范围。此处没有复现整套退火算法 |
| [Le Guen 和 Thome，DILATE，2019](https://arxiv.org/abs/1909.09020) | 在序列预测中区分形状失真和时间失真 | 拆分形状误差与时序误差已有研究。这里不在所有时间配对中做动态时间规整 |
| [Coulter，Pure Pursuit 报告，1992](https://publications.ri.cmu.edu/implementation-of-the-pure-pursuit-path-tracking-algorithm) | 沿路径寻找给定前视距离的点 | 圆周求交属已有几何操作。本轮以每段标注弦长调整采样位置，检查训练误差的自洽性 |

目标清单取自项目原始地图包中 prediction/prediction_scenes.json，文件摘要。场景切分遵循官方 [splits.py](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/prediction/splits.py)。用本机安装的 nuScenes-devkit 1.1.10 [指标实现](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/prediction/metrics.py)复核。全程最大距离恰为 2 米时，官方开发工具按漏失计，SparseDrive 本项目先前的匹配口径按命中计。六条输出送入 Top-10 时实际只用六条。所有同表比较固定六条，不拿不同候选预算的公开分数作同条件比较。

针对发现的静态车道收益，另查了以下工作。它们限制了可主张的内容。

- [LaneGCN，Liang 等](https://arxiv.org/abs/2007.13732) 已用车道图处理车与道路的相互作用。让运动预测读取车道本身缺乏新意。
- [PnPNet，Liang 等](https://arxiv.org/abs/2005.14711) 已研究跟踪在联合感知和预测训练中的作用。这里的视觉主干与原生跟踪固定，实验无法支持端到端训练改善检测的说法。
- [Gu 等，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Gu_Producing_and_Leveraging_Online_Map_Uncertainty_in_Trajectory_Prediction_CVPR_2024_paper.pdf) 将在线建图的不确定性提供给轨迹预测器。[Delving into Mapping Uncertainty for Mapless Trajectory Prediction](https://arxiv.org/abs/2507.18498) 进一步涉及场景相关的门控。额外拼接置信度或增加门控已有相近研究。
- [Zheng 等，WACV 2023](https://openaccess.thecvf.com/content/WACV2023/html/Zheng_Robustness_of_Trajectory_Prediction_Models_Under_Map-Based_Attacks_WACV_2023_paper.html) 研究了轨迹模型对地图扰动的敏感性。本项目的压力测试限定为刚体配准偏差，它只能解释这个接口对指定偏移的响应。

后续若做地图配准，必须在同一地图、同一相机流、同样候选预算下比较直接接图，并且把整帧共同误差和单车的检测误差分开检验。当前的地图补充实验只验证了输入的价值，尚未证明一种新的误差估计方法。
