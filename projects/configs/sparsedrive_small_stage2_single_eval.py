_base_ = './sparsedrive_small_stage2.py'

num_gpus = 1
batch_size = 1
data = dict(samples_per_gpu=1, workers_per_gpu=2, test=dict(samples_per_gpu=1))
model = dict(
    img_backbone=dict(pretrained=None),
    head=dict(
        det_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_det_900.npy')),
        map_head=dict(instance_bank=dict(anchor='data/kmeans_eval/kmeans_map_100.npy')),
        motion_plan_head=dict(
            motion_anchor='data/kmeans_eval/kmeans_motion_6.npy',
            plan_anchor='data/kmeans_eval/kmeans_plan_6.npy',
        ),
    ),
)
