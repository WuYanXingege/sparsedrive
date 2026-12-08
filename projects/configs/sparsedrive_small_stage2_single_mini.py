_base_ = "./sparsedrive_small_stage2_single_benchmark.py"

version = "mini"
data_root = "data/nuscenes-mini/"
anno_root = "data/infos/mini/"
single_gpu_stage2 = dict(train_samples=323)
model = dict(
    head=dict(
        det_head=dict(instance_bank=dict(anchor="data/kmeans_smoke/kmeans_det_900.npy")),
        map_head=dict(instance_bank=dict(anchor="data/kmeans_smoke/kmeans_map_100.npy")),
        motion_plan_head=dict(
            motion_anchor="data/kmeans_smoke/kmeans_motion_6.npy",
            plan_anchor="data/kmeans_smoke/kmeans_plan_6.npy",
        ),
    ),
)
data_basic_config = dict(version="v1.0-mini", data_root=data_root)
eval_config = dict(
    version="v1.0-mini",
    data_root=data_root,
    ann_file=anno_root + "nuscenes_infos_val.pkl",
)
data = dict(
    train=dict(
        version="v1.0-mini",
        data_root=data_root,
        ann_file=anno_root + "nuscenes_infos_train.pkl",
    ),
    val=dict(
        version="v1.0-mini",
        data_root=data_root,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=eval_config,
    ),
    test=dict(
        version="v1.0-mini",
        data_root=data_root,
        ann_file=anno_root + "nuscenes_infos_val.pkl",
        eval_config=eval_config,
    ),
)
