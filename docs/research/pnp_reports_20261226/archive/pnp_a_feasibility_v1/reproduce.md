# 复算与断点

恢复前在原运行临时目录核对 lock 及 code 哈希、GPU 空闲和剩余空间，保留完整场景的 json/npz 对。相同 runner network 改用新日志名，按场景顺序重建。仅同源哈希一致的完成场景可跳过，不完整场景从零开始，严禁跨版本拼接。异序复放依赖同进程前两场景，若在二者之间中断且尚无 reverse.json 则必须单独恢复该工程检查后才能验收。聚合和统计在完整模型验收后运行，run_numeric 输出目录必须不存在。tmp 下的 D 视图由 meta 从只读索引重建；归档不依赖 tmp。历史工程故障见 lock/repairs 和 logs/gpu*。线程上限及缓存路径见 runner。全流程不写 Git，不更新模型。

数据索引只读取混合文件的结构、键名和主键以定位 D，按白名单预读 D 字段，索引的历史整包 SHA 不作本次整包复算声明。在线键逐帧见 inputs/online.csv，j、raw、pred_id、类别的连续 int64 数组摘要配合场景与样本主键锁定。后续逐行顺序见 inputs/rows.csv。inputs/离线文件 含 G/E/F/y/log/fold。inputs/离线文件 含逐录制 S/T/n/m/fold，顺序为原 log_token 字典序。折内均保持原数据顺序。a*/numeric 的 draws 与 weights 均按点估计、字典序 40 个逐删、5000 个抽样排列，列依次 VS 或 VARX。a2/离线文件 保存各错位分量。a2/log_contribution.csv 各单字母列是对全体点估计的可加贡献，mean_ 列为录制内部均值。a2/angles.csv 单位度，norm 为单位化前范数。图中粗线是 95%，细线是 97.5%，数字为折号，红色代表非正。蓝色区间均为原口径成簇重算。
