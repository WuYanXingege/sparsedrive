_base_ = "./sparsedrive_small_stage2.py"

# Official trainval budget: 586 attempts of 48 samples per nominal epoch.
num_gpus = 1
batch_size = 1
accumulation = 48
train_samples = 28130
updates_per_epoch = train_samples // 48
num_iters_per_epoch = updates_per_epoch * accumulation
num_epochs = 10
single_gpu_stage2 = dict(train_samples=train_samples)
model = dict(img_backbone=dict(pretrained="ckpt/resnet50-19c8e357-weights-only.pth"))

data = dict(samples_per_gpu=batch_size, workers_per_gpu=2)
runner = dict(max_iters=num_iters_per_epoch * num_epochs)
evaluation = dict(interval=runner["max_iters"])
checkpoint_config = dict(
    type="SingleGpuCheckpointHook",
    interval=200 * accumulation,
    max_keep_ckpts=3,
    create_symlink=False,
)

# Match the initial per-microbatch scale of the reference before dynamic scaling.
fp16 = dict(_delete_=True, loss_scale=dict(init_scale=32.0 * accumulation))
optimizer_config = dict(cumulative_iters=accumulation)
lr_config = dict(policy="UpdateCosineAnnealing", warmup_iters=500)
