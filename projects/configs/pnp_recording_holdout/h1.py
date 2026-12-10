_base_ = '../pnp_state_protocol/scene.py'

# Only the test split is instantiated by tools/test.py. The empty training metadata
# from conversion is never loaded and no training pipeline is invoked.
h1_root = '../reproduction_assets/pnp_recording_holdout_v1/'
h1_validation = dict(data_root=h1_root + 'nuscenes/', version='v1.0-trainval',
                     ann_file=h1_root + 'infos/nuscenes_infos_val.pkl')
data = dict(train=None, val=dict(**h1_validation, eval_config=h1_validation),
            test=dict(**h1_validation, eval_config=h1_validation, samples_per_gpu=1))
