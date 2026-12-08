_base_ = './sparsedrive_small_stage2_single_eval.py'

version = 'mini'
data_root = 'data/nuscenes-mini/'
anno_root = 'data/infos/mini/'
eval_config = dict(
    data_root=data_root, version='v1.0-mini', ann_file=anno_root + 'nuscenes_infos_val.pkl',
)
data_basic_config = dict(data_root=data_root, version='v1.0-mini')
data = dict(
    train=dict(**data_basic_config, ann_file=anno_root + 'nuscenes_infos_train.pkl'),
    val=dict(**data_basic_config, ann_file=anno_root + 'nuscenes_infos_val.pkl', eval_config=eval_config),
    test=dict(**data_basic_config, ann_file=anno_root + 'nuscenes_infos_val.pkl', eval_config=eval_config),
)
