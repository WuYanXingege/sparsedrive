# 检测写入与诊断边界

![分叉](flow.png)

运行配置见 pnp_full_validation_v1/resolved_config.py。检测 InstanceBank 有 900×256 个普通特征。get 把历史 anchor 投到当前坐标。有效 update 将 600 个历史特征放在前部，用当前分类最大值的 topk 补 300 行。此后细化只更新表征，cache 直接 gather 最终行。检测 feat_grad=False 约束初始可学习特征，不能据此断言当前帧视觉路径没有梯度。cache 对特征、anchor 和置信度 detach，切断跨帧图。本轮全程 eval/no_grad。

* memory_write.trace 记录实际 topk 和 update 前副本。cache 采用 max(p,0.6×历史置信度)，p 为最大类别 sigmoid。核对实际 ID 重排与特征 gather，逐值比对缓存与下一次 u。原始 update 的 300 个行号见 update，最终行到槽的逆映射见 idx，rank 为槽分数。新生行不回推前驱。
* 解码依据每行最大分类选 300 个实例，乘中心质量 q 再排序。用实例 ID 仅回查本帧解码行，验证唯一性、分数和轨迹，历史来源只认 gather。运动门槛 p×q ≥ 0.2。InstanceQueue 的 ID 关联另看历史 confidence > 0.2。运动类别合并除行人、锥桶和护栏外归 car，锥桶与护栏不参与两类。转全局后按合并类自车距离过滤。
* 先运行连续 A，按上一写入私有化 pre，只改检测 cached_feature。检测与地图 bank、运动队列、DN、随机数恢复，hook 每步清空。同帧同快照以槽和写入字节去重。每场景首帧 SceneReset。签名覆盖张量和列表，未递归字典或逐值签名标量、RNG。独立单行重放复核 A 输出和缓存哈希，首场景反序复核所有分支。未单独验收地图与规划解码。
* GT 只在封存后进入 memory_results。范围内全部同类行与 GT 全局 XY 距离 <2m 连边，匈牙利大罚值优先最大基数，再最短总距离。GT 依 annotation 的 instance_token 对齐，缺标注不跨越填充。互唯要求双端度均为一。归属仅是空间代理。W4 从 t−1 回溯四次，无链为 unknown。历史中心看 GT，和链上输出分开统计。
* 原生比较复用已校验 T2 真值，按 D token 枚举，原 format_motion_results、范围过滤、accumulate。独立实现按分数降序，同分逆行序，中心与末点分别占用，末点使用有效未来最后一步，最近未占用 GT 的 minFDE <2m 才命中。无未来不能命中，仍计 GT。完整路径以 12 步中最大距离 ≤2m 的模式存在为边，最大一对一覆盖。共同中心的 MR 用所有模式最大误差均 >2m。幸存者子集依赖两臂输出。
