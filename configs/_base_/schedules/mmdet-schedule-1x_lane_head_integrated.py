# training schedule for 1x
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=40, val_begin=40, val_interval=1) 
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate
# param_scheduler = [
#     dict(
#         type='LinearLR', start_factor=1, end_factor=0.01, by_epoch=True),
#     # dict(
#     #     type='MultiStepLR',
#     #     begin=0,
#     #     end=12,
#     #     by_epoch=True,
#     #     milestones=[8, 11],
#     #     gamma=0.1)
# ]



# optimizer
# optim_wrapper = dict(
#     type='OptimWrapper',
#     # optimizer=dict(type='SGD', lr=0.0001, momentum=0.9, weight_decay=0.0001),#) # original param values
#     # optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
#     paramwise_cfg = dict(
#         custom_keys={'bbox_head': dict(lr_mult=0.0)} #freeze the bbox_head (for a specific task.. should be commented if found in the main code)
#     )
# )

optimizer = dict(
    type='AdamW',
    lr=1e-4,
    weight_decay=1e-4,
    # paramwise_cfg=dict(
    #     custom_keys={
    #         'backbone': dict(lr_mult=0.1),
    #         'neck': dict(lr_mult=1.0),
    #         'head': dict(lr_mult=1.0),
    #     },
    #     bias_decay_mult=0.0,
    #     norm_decay_mult=0.0
    # )
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=optimizer,
    clip_grad=dict(max_norm=3)
)

param_scheduler = [
    # Warmup phase (linear increase)
    dict(
        type='LinearLR',
        start_factor=0.01,
        by_epoch=False,
        begin=0,
        end=1000  # warmup_iters
    ),
    # Cosine annealing after warmup
    dict(
        type='CosineAnnealingLR',
        T_max=1237700, 
        eta_min=1e-6,
        by_epoch=False,
        begin=1000
    )
]




# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=False, base_batch_size=16)
