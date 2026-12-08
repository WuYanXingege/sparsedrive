_base_ = './long.py'

model = dict(head=dict(belief_config=dict(variant='D', orbu=True)))
