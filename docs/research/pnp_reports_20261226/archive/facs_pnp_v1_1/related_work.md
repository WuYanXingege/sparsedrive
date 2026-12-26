# 直接相关工作核查

表中预算指冻结每帧每原始检测类别名额。未来比较专指两个检测候选之间的预测分布显式关系。末列限定为本次核对到的证据，未见表示未核实等价试验。

|工作|输入及学习信号|跨候选未来比较|预算|去重与未来覆盖|
|---|---|---|---|---|
|[Learning NMS](https://arxiv.org/abs/1705.02950)|框与分数，按检测匹配监督保留|无|未固定|检测去重|
|[Relation Networks](https://arxiv.org/abs/1711.11575)|外观、几何、排序，目标识别与重复移除|无|未固定|重复检测|
|[Seeing without Looking](https://openaccess.thecvf.com/content_CVPR_2020/papers/Pato_Seeing_without_Looking_Contextual_Rescoring_of_Object_Detections_for_AP_CVPR_2020_paper.pdf)|检测输出上下文，AP 重评分|无|未固定|评估检测排序|
|[ByteTrack](https://github.com/FoundationVision/ByteTrack)|轨迹和高低分检测，二次关联|无六模式比较|动态|低分恢复与身份|
|[DenseTNT](https://arxiv.org/abs/2108.09640)|场景与稠密目标点，优化目标点集合|同一对象多终点|模式预算|多解覆盖，未核实跨检测去重|
|[FutureDet](https://arxiv.org/abs/2203.16297) · [代码](https://github.com/neeharperi/FutureDet)|LiDAR，未来位置检测及关联|未见同构分布边|未固定|预测检测质量|
|[ViP3D](https://arxiv.org/abs/2208.01582) · [代码](https://github.com/Tsinghua-MARS-Lab/ViP3D)|相机和 agent queries，跟踪预测联合学习|未见等价动作边|未固定|EPA 纳入误检|
|[ForeSight](https://arxiv.org/abs/2508.07089)|流式视觉和多假设预测记忆，联合检测预测|历史预测影响新检测|未固定|检测及预测，未见固定集合交换试验|
|[Recall to Predict](https://arxiv.org/abs/2605.01393)|运动库检索、离散选取及几何精修，混合模型和多样性目标|单对象锚点多样性|模式预算|多模态轨迹选择|

检测去重、上下文调分、低分补回和轨迹集合选择各有先例。FACS 只检验在保留同一批强候选后，加入候选间显式未来关系能否让冻结的弱行交换优于当前竞争、单目标质量和恒速关系。交换、二元打分、校准和指标监督均不单列为创新。文献核查限于链接所指原文及公开仓库说明，没有对这些方法开展统一重训。
