_base_ = [
    "../base_CDiffLane.py",
    "dataset_culane_CDiffLane.py",
    "../../_base_/default_runtime.py",
]

# custom imports
custom_imports = dict(
    imports=[
        "libs.models",
        "libs.datasets",
        "libs.core.bbox",
        "libs.core.anchor",
        "libs.core.hook",
    ],
    allow_failed_imports=False,
)

cfg_name = "CDiffLane_culane_dla34.py"

# 0.44 reproduces paper Table 1 with pretrain/cd_lane.pth (F1@50 81.26, Cross FP 893).
model = dict(test_cfg=dict(conf_threshold=0.44))

# Hyperparameters below follow the config stored in the released pretrain/cd_lane.pth
# (15 epochs, batch 16, AdamW lr 6e-4, cosine to 0). That run validated on test.txt
# every 3 epochs; here validation stays on val.txt.
total_epochs = 15
evaluation = dict(interval=3)
checkpoint_config = dict(interval=total_epochs)

data = dict(samples_per_gpu=16)  # single GPU setting

# optimizer
optimizer = dict(type="AdamW", lr=6e-4)
optimizer_config = dict(grad_clip=None)

# learning policy
lr_config = dict(policy="CosineAnnealing", min_lr=0.0, by_epoch=False)

log_config = dict(
    hooks=[
        dict(type="TextLoggerHook"),
        dict(type="TensorboardLoggerHookEpoch"),
    ]
)

# Paper supp. A: alpha is fixed early in training, then learnable. The number of
# frozen epochs is not stated; 3 matches the 3-epoch stage-1 checkpoint
# (pretrain/epoch_3_2.pth, alpha all zeros) shipped with the weights.
custom_hooks = [dict(type="AlphaFreezeHook", unfreeze_epoch=3)]
