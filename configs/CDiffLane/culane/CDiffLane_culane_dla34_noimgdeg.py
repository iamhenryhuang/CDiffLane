_base_ = ["CDiffLane_culane_dla34.py"]

cfg_name = "CDiffLane_culane_dla34_noimgdeg.py"

# Ablation (paper Table 3, "Cold + None"): no image degradation in training or testing.
# The backbone zoom is the identity at every step; everything else matches the main config.
model = dict(backbone=dict(max_extra_scale=0.0))
