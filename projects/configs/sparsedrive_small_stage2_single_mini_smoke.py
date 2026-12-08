_base_ = "./sparsedrive_small_stage2_single_mini.py"

accumulation = 1
runner = dict(max_iters=50)
optimizer_config = dict(cumulative_iters=accumulation)
fp16 = dict(loss_scale=dict(init_scale=32.0))
lr_config = dict(warmup_iters=4)
checkpoint_config = dict(interval=25)
evaluation = dict(interval=runner["max_iters"])
log_config = dict(interval=5)
custom_hooks = [dict(type="SingleGpuTrainingAuditHook", priority="HIGH")]
