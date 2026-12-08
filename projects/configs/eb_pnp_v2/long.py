_base_ = '../eb_pnp_v1/development.py'

s1_root = '../reproduction_assets/trainval06_eb_pnp_s1/'
val = dict(data_root=s1_root + 'nuscenes/', version='v1.0-trainval',
           ann_file=s1_root + 'infos/nuscenes_infos_val.pkl')
data = dict(
    train=dict(data_root=s1_root + 'nuscenes/', ann_file=s1_root + 'infos/nuscenes_infos_train.pkl'),
    val=dict(**val, eval_config=val),
    test=dict(**val, eval_config=val, samples_per_gpu=1),
)

single_gpu_stage2 = dict(train_samples=1503)
num_iters_per_epoch = 1488
runner = dict(max_iters=4608)
lr_config = dict(warmup_iters=8)
checkpoint_config = dict(interval=768, max_keep_ckpts=2)
log_config = dict(interval=48)
evaluation = dict(interval=4608)
custom_hooks = [
    dict(type='SingleGpuTrainingAuditHook', priority='HIGH'),
    dict(type='StudySampleTraceHook', priority='NORMAL'),
    dict(type='SingleGpuTrainingBenchmarkHook', warmup=48, priority='LOWEST'),
    dict(type='EBParameterAuditHook', priority='LOWEST'),
]
