# 回波归属审计

本项在看到 2 m 全体匹配下零点行人受损之后追加。只读当前帧的全姿态标注与已有回波，供事后诊断。射线门内的点对应哪一个真实目标并不可在线观测。即使落在标注框内，也不保证是这个行人的身体表面，且真值框位置与点云标注存在直接关联。

**本机接口**　`rematch/local/{dev,archive}离线文件` 中所有点数组与上级 `local/{dev,archive}离线文件` 的 points 行完全一致。文件由 owners.py 重新从每个有导出行人检测的原始点云重建，逐行检查五列相等，并验证所有文件和帧 token 串接的 SHA-256 摘要。

| 字段 | 含义 |
|---|---|
| owner，owner_positive | 按该检测在 2 m 档的原始匹配，分别以全体和至少一个 LiDAR 点的行人标签为目标。1 为该真实身份的框内，2 为其他行人框内，3 为其余类别或未映射类别的标注框内，0 为所有标注框外。按 1、2、3、0 的先后优先级。未匹配时不可能有 1。 |
| owner_overlap | 该点同时落在至少两个标注框内。 |
| point_ped_identity | 该点命中唯一行人框时记录其实例号。不在任何行人框内为 −1，落入多个行人框为 −2。 |
| point_scan_row | 该点在本帧原始 .pcd.bin 中的行号，配合检测的 frame 可去重。 |
| start | CSR 偏移，第 i 个检测对应 `[start[i], start[i+1])`。 |
| match_all，match_positive | 每个检测原始匹配的行人在本批所有帧的行人 GT 表中的全局下标。正点与全体下标共用同一张表。未匹配为 −1。 |
| row_all，row_positive | 对应本帧 infos 中 gt_boxes 列表的原始行号，未匹配为 −1。 |
| identity_all，identity_positive | 对应 gt_boxes 行的 instance_inds，未匹配为 −1。 |
| npts_all，npts_positive | 旧匹配行人的元数据 num_lidar_pts，未匹配为 −1。 |
| owned_all，owned_positive | 此检测整个局部缓存里落在本人框内的点数，未匹配为 0。局部缓存范围比实际估计门宽。 |
| token，frame，det_j | 帧顺序，每个检测所属的帧下标，每个检测在该帧导出前 300 个预测中的原索引。 |
| gt_identity，gt_npts，gt_counted，gt_frame，gt_row | 全体 GT 逐行的实例号、元数据原始点数、重新计算的框内点数、所在帧下标、对应 infos 行。无检测帧未扫描点云，gt_counted 为 −1。 |

用世界系标注四元数、完整车辆姿态和 LiDAR 标定计算箱体三个局部轴。先做外接球检索，再在箱体局部坐标同时检查长宽高的六个面。未用仅保留偏航角的二维框近似，也未给标签人工扩边。原始点云可重复出现在不同预测框的邻域，owner 随原匹配目标而定。
