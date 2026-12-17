# 分片和统计字典

本机根目录 /home/ee615/pnp_dynamic_motion_v1。每个 scene-*.pkl 以场景为单位保存有序帧，配套 JSON 含协议签名、SHA256、冻结参数与 buffer 哈希、场景输出和状态摘要、累计写入计数及资源。前两场景工程复跑摘要包括检测、地图、运动和两 bank 的核心张量、队列特征和 anchor。未逐字节签名所有随机数、元数据和规划输出。

* X 为 FP32 每行 3011 维。字段宽度依次为 11 anchor、1 分类概率、256 当前特征、256 anchor_embed、1536 模式查询、144 原始增量、768 历史特征、33 历史 anchor、3 历史最大概率、3 时间差。历史按旧到新左补零，dt>0 为有效掩码。src 为槽对应的原始行，无效为 −1。预测 ID 和分数见 b，来源 ID 必须一致。时间戳 time 使用微秒。
* 预测路径为前 300 行，raw 给出全行号，decoded 和 mode 分别为原解码和模式序，quality 为中心质量。训练路径从第 301 行开始，独立保留全部匹配，包括未解码行，train 保存目标、时间掩码和训练标注索引。ev 是固定评测匹配，不用来选择训练或预测对象。cohort.pkl 仅含完整未来两类，身份由官方 instance 表下标表示，逐条对照 sample_annotation。
* oof0-scene-*.pkl 保留折外过阈值预测和摘要变化，低分行同样实际前向并计入全输出哈希。native.pkl 是由 A0 生成的原生过滤对象与 GT，后续头只替换轨迹，保持分数、索引、顺序不变。每个头单独运行项目原生评分和逐帧独立匹配。
* strict.csv 的 recover、lost、keep、fail 相对于 A0，paired_ 列相对于 ref。位移为对 ref 同模式逐时刻均值。bin0 至 bin5 的边界为 0、1、1.5、2、2.5、4、无穷。fast 为因果速度至少 5 m/s，eligible 另要求至少两槽，pred 看冻结检测速度，both 取交集。速度未知不补零。turn 与分箱均只作事后解释。
* paired_ci 中 MR 比较为左项减右项，B=GM−FM，T=I1−FM，M=I2−FM，R-FreeGain=R−R-Free，level 表示单组 MR。EPA 按 FM 减对照。valid 仅统计分母非零的重采样。leave_one_log_out 为逐删值。区间条件于已有预测，未覆盖重新训练不确定性。
