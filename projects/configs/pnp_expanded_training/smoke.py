_base_ = './train.py'
runner = dict(max_iters=192)
custom_hooks = [
    dict(type='T2TrainingStateHook',priority='HIGH'),
    dict(type='SingleGpuTrainingBenchmarkHook',warmup=48,priority='LOWEST')]
