_base_ = [
    "../base_CDiffLane.py",
    "dataset_tusimple_CDiffLane.py",
    "../../_base_/default_runtime.py",
]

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

cfg_name = "CDiffLane_tusimple_r34.py"

# Paper Table 2: ResNet-34 on TuSimple. No released TuSimple weights, so settings follow
# supp. A (70 epochs, batch 24, AdamW 5e-4, cosine). Values not given by the paper
# (seg classes, test threshold / NMS) follow CLRNet's TuSimple config.
model = dict(
    backbone=dict(
        _delete_=True,
        type="ResNetWrapper",
        resnet="resnet34",
        pretrained=True,
        replace_stride_with_dilation=[False, False, False],
        out_conv=False,
    ),
    bbox_head=dict(
        loss_seg=dict(num_classes=7),  # 6 lane slots in seg_label + background
    ),
    test_cfg=dict(
        conf_threshold=0.40,
        nms_topk=5,
        ori_img_w=1280,
        ori_img_h=720,
        cut_height=160,
    ),
)

total_epochs = 70
evaluation = dict(interval=10, metric="Accuracy")
checkpoint_config = dict(interval=10)

optimizer = dict(type="AdamW", lr=5e-4)
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy="CosineAnnealing", min_lr=0.0, by_epoch=False)

log_config = dict(
    hooks=[
        dict(type="TextLoggerHook"),
        dict(type="TensorboardLoggerHookEpoch"),
    ]
)

# alpha fixed for the first 20% of training, the same fraction as CULane (3 of 15 epochs).
custom_hooks = [dict(type="AlphaFreezeHook", unfreeze_epoch=14)]
