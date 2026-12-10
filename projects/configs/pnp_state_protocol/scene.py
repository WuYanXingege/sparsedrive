_base_ = '../pnp_joint_refinement/a_long.py'

temporal_boundary_policy = 'scene_reset'
# The replay scorer already holds the verified prediction list in memory.
evaluation = dict(dump_raw_results=False)
