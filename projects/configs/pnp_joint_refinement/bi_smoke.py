_base_ = './bi_long.py'
runner = dict(max_iters=192)
lr_config = dict(warmup_iters=1)
evaluation = dict(interval=192)
checkpoint_config = dict(interval=192)
