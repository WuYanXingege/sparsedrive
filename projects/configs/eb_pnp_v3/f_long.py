_base_ = '../eb_pnp_v2/long.py'

model = dict(head=dict(belief_config=dict(
    variant='F', orbu=True, ctuf_warmup_updates=8, ctuf_scale=0.01, ctuf_loss_weight=0.1,
)))
