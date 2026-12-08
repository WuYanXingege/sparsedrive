_base_ = './development.py'
model = dict(head=dict(belief_config=dict(variant='E', evidence=dict(attention_dim=145))))
