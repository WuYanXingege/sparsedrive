_base_ = '../sparsedrive_small_stage2_single.py'

train_root = '../reproduction_assets/trainval_interface/nuscenes-trainval-subset/'
train_infos = '../reproduction_assets/trainval_interface/infos/nuscenes_infos_train.pkl'
val_root = 'data/nuscenes-mini/'
val_infos = 'data/infos/mini/nuscenes_infos_val.pkl'
eval_config = dict(data_root=val_root, version='v1.0-mini', ann_file=val_infos)
data = dict(
    train=dict(data_root=train_root, ann_file=train_infos),
    val=dict(**eval_config, eval_config=eval_config),
    test=dict(**eval_config, eval_config=eval_config, samples_per_gpu=1),
)

load_from = 'ckpt/sparsedrive_stage2.pth'
single_gpu_stage2 = dict(
    initialization='stage2', train_samples=122, local_model=True,
    stage2_sha256='a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad',
)
model = dict(
    img_backbone=dict(pretrained=None),
    head=dict(
        type='EBPnPHead',
        belief_config=dict(
            variant='A',
            memory=dict(num_instances=128, history_frames=2, min_detection_score=0.05),
            loss_weights=dict(belief=0.1, association=0.05, existence=0.05, rejection=0.1, uncertainty=0.05),
        ),
        det_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_det_900.npy')),
        map_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_map_100.npy')),
        motion_plan_head=dict(
            motion_anchor='data/kmeans_eval/kmeans_motion_6.npy',
            plan_anchor='data/kmeans_eval/kmeans_plan_6.npy',
        ),
    ),
)

runner = dict(max_iters=96)
lr_config = dict(warmup_iters=1)
checkpoint_config = dict(interval=48, max_keep_ckpts=2)
log_config = dict(interval=12)
evaluation = dict(interval=96)
custom_hooks = [
    dict(type='SingleGpuTrainingAuditHook', priority='HIGH'),
    dict(type='SingleGpuTrainingBenchmarkHook', warmup=12, priority='LOWEST'),
    dict(type='EBParameterAuditHook', priority='LOWEST'),
]
