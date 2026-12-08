_base_ = "./sparsedrive_small_stage2_single.py"

runner = dict(max_iters=288)
lr_config = dict(warmup_iters=2)
checkpoint_config = dict(interval=144)
evaluation = dict(interval=runner["max_iters"])
log_config = dict(interval=24)
custom_hooks = [dict(type="SingleGpuTrainingBenchmarkHook", warmup=50, priority="LOWEST")]
