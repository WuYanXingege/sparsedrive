_base_ = '../sparsedrive_small_stage2_single.py'
custom_imports = dict(imports=['reproduction.t2_training'], allow_failed_imports=False)
t2_root = '../reproduction_assets/pnp_expanded_training_v1/'
s1_root = '../reproduction_assets/trainval06_eb_pnp_s1/'
train_samples = 4034
# Nominal epoch length; the runner ends at a complete accumulation boundary.
num_iters_per_epoch = train_samples
updates_per_epoch = train_samples // 48
target_updates = 10 * train_samples // 48
target_microsteps = target_updates * 48
warmup_updates = max(1, round(target_updates * 500 / 5860))
load_from = 'ckpt/sparsedrive_stage1.pth'
single_gpu_stage2 = dict(initialization='stage1', local_model=True,
                        train_samples=train_samples, new_state_prefixes=())
model = dict(
    img_backbone=dict(pretrained=None, norm_eval=True),
    head=dict(
        det_head=dict(instance_bank=dict(anchor='data/kmeans_smoke/kmeans_det_900.npy')),
        map_head=dict(instance_bank=dict(anchor='data/kmeans_smoke/kmeans_map_100.npy')),
        motion_plan_head=dict(motion_anchor='data/kmeans_eval/kmeans_motion_6.npy',
                              plan_anchor='data/kmeans_eval/kmeans_plan_6.npy')))
data = dict(
    train=dict(data_root=t2_root + 'nuscenes/',
               ann_file=t2_root + 'infos/nuscenes_infos_train.pkl'),
    val=dict(data_root=s1_root + 'nuscenes/', ann_file=s1_root + 'infos/nuscenes_infos_val.pkl',
             eval_config=dict(data_root=s1_root + 'nuscenes/',ann_file=s1_root + 'infos/nuscenes_infos_val.pkl')),
    test=dict(data_root=s1_root + 'nuscenes/', ann_file=s1_root + 'infos/nuscenes_infos_val.pkl',
              eval_config=dict(data_root=s1_root + 'nuscenes/',ann_file=s1_root + 'infos/nuscenes_infos_val.pkl'),
              samples_per_gpu=1))
runner = dict(max_iters=target_microsteps)
lr_config = dict(warmup_iters=warmup_updates)
checkpoint_config = None
custom_hooks = [
    dict(type='T2TrainingStateHook', priority='HIGH'),
    dict(type='T2RollingCheckpointHook', interval=96*48, priority='VERY_LOW'),
    dict(type='SingleGpuTrainingBenchmarkHook',warmup=48,priority='LOWEST')]
evaluation = dict(interval=target_microsteps, dump_raw_results=False)
temporal_boundary_policy = 'scene_reset'
profile_subset_inference = True
log_config = dict(interval=48)

single_gpu_stage2['stage1_sha256'] = '9e004f02486777134ed4e7d3a42faff79887d464aaf0f4eb6de328a4bfb47820'
