_base_ = '../sparsedrive_small_stage2_single.py'

s1_root = '../reproduction_assets/trainval06_eb_pnp_s1/'
val = dict(data_root=s1_root + 'nuscenes/', version='v1.0-trainval',
           ann_file=s1_root + 'infos/nuscenes_infos_val.pkl')
data = dict(
    train=dict(data_root=s1_root + 'nuscenes/', ann_file=s1_root + 'infos/nuscenes_infos_train.pkl'),
    val=dict(**val, eval_config=val),
    test=dict(**val, eval_config=val, samples_per_gpu=1),
)
load_from = 'ckpt/sparsedrive_stage2.pth'
single_gpu_stage2 = dict(
    initialization='stage2', local_model=True, train_samples=1503,
    stage2_sha256='a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad',
    new_state_prefixes=('head.joint_refinement.',),
)
model = dict(
    img_backbone=dict(pretrained=None),
    head=dict(type='JointPnPHead', variant='A',
              det_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_det_900.npy')),
              map_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_map_100.npy')),
              motion_plan_head=dict(motion_anchor='data/kmeans_eval/kmeans_motion_6.npy',
                                    plan_anchor='data/kmeans_eval/kmeans_plan_6.npy')),
)
num_iters_per_epoch = 1488
runner = dict(max_iters=18432)
lr_config = dict(warmup_iters=32)
checkpoint_config = dict(interval=4608, max_keep_ckpts=2)
evaluation = dict(interval=18432)
log_config = dict(interval=48)
profile_subset_inference = True
custom_hooks = [
    dict(type='SingleGpuTrainingAuditHook', priority='HIGH'),
    dict(type='StudySampleTraceHook', priority='NORMAL'),
    dict(type='SingleGpuTrainingBenchmarkHook', warmup=48, priority='LOWEST'),
    dict(type='EBParameterAuditHook', parameter_prefix='head.joint_refinement.', priority='LOWEST'),
]
