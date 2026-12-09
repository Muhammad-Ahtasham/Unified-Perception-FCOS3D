#lane head related configs
# ceph_cfg = ""
# compose_params = dict(bboxes=False, keypoints=True, masks=True)
# img_scale = (int(864), int(288))
# h_crop = (0, int(864))

view_distance = 5
inv_view_distance = 5
num_ref_point = 2
num_lane_classes = 2
proposal_heatmap_thr = 0.6
range_method = "field"
norm_cfg = dict(type="BN2d", requires_grad=True)
maskAct = "Hsigmoid" 
length_scale = 0
field_scale = None
mask_down_scale = 8

loss_weights = dict(
    hm_weight=2.5,
    kps_weight=0.4,
    row_weight=1.5,
    range_weight=2.,
    lane_type_weight=[
        1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0
    ],
    row_ce_weight=1.0,
    len_loss_weight=1.0,
    auxiliary_mask_loss_weight=[0.5, 0.5, 0.5, 0.5],
    d2_loss_weight=0.5,
    smooth_weight=0.0,
    view_distance=view_distance,
    inv_view_distance=inv_view_distance,
    num_ref_point=num_ref_point,
    length_scale=length_scale,
    field_scale=field_scale,
    #length_bg_weight=[-1, 0.1],
    field_bg_weight=[-1, 0.1],
    attr_bg_weight=0.1,
    mask_bg_weight=[-1, 0.1],
    maskAct=maskAct,
    reg_smooth_l1=True,
    rank_lane_type_weight=1.0,
    rank_lane_color_weight=1.0,
    rank_side_type_weight=1.0,
    rank_lane_mask_weight=0.0,
    rank_side_mask_weight=0.0,
    rank_lane_mask_kernel=None,
    rank_side_mask_kernel=None,
)

# model settings
model = dict(
    type='FCOSMono3D',
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32
    ),
    backbone=dict(
        type='mmdet.ResNet', 
        depth=18, 
        num_stages=4, 
        out_indices=(0, 1, 2, 3),
        # frozen_stages=0,  # Uncomment if you want to freeze some stages
        norm_cfg=dict(type='BN', requires_grad=True),  # Changed from False to True
        norm_eval=False,  # Changed from True to False to allow training
        style='pytorch', 
        init_cfg=dict(
            type='Pretrained', 
            checkpoint='torchvision://resnet18'  # Use torchvision pretrained checkpoint
        ),
    ),
    neck=dict(
        type='mmdet.FPN', 
        in_channels=[64, 128, 256, 512],  # Changed to match ResNet-18 channel depths
        out_channels=256, 
        start_level=1, # was 1, 
        add_extra_convs='on_output', 
        num_outs=5, 
        relu_before_extra_convs=True
    ),
    bbox_head=dict(
        type='FCOSMono3DHead',
        num_classes=10, # classes
        in_channels=256,
        stacked_convs=2,
        feat_channels=256,
        use_direction_classifier=True,
        diff_rad_by_sin=True,
        pred_attrs=False,
        pred_velo=True,
        dir_offset=0.7854,  # pi/4
        dir_limit_offset=0,
        strides=[8, 16, 32, 64, 128],
        group_reg_dims=(2, 1, 3, 1, 2),  # offset, depth, size, rot, velo
        cls_branch=(256, ),
        reg_branch=(
            (256, ),  # offset
            (256, ),  # depth
            (256, ),  # size
            (256, ),  # rot
            ()  # velo
        ),
        dir_branch=(256, ),
        loss_cls=dict(
            type='mmdet.FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0),
        loss_dir=dict(
            type='mmdet.CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        # loss_attr=dict(
        #     type='mmdet.CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        loss_centerness=dict(
            type='mmdet.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        bbox_coder=dict(type='FCOS3DBBoxCoder', code_size=7),
        norm_on_bbox=True,
        centerness_on_reg=True,
        center_sampling=True,
        conv_bias=True,
        dcn_on_last_conv=False),

    lane_head=dict(
        type="FieldLaneHead",
        in_channel=256,
        ActType="ReLU",
        maskAct=maskAct,
        mask_property_group=dict(
            line_mask=(2, 0, 1),
            laneline_type=(13, 2, 1),
            laneline_color=(6, 2, 1),
            roadside_type=(6, 2, 1),
            roadside_length=(1, 0, 2),
            laneline_length=(1, 0, 2),
            roadside_offset=(num_ref_point, 0, 1),
            laneline_offset=(num_ref_point, 0, 1),
            roadside_field=(num_ref_point, 0, 2),
            laneline_field=(num_ref_point, 0, 2),
            roadside_view=((view_distance - 1) * num_ref_point, 0, 2),
            laneline_view=((view_distance - 1) * num_ref_point, 0, 2),
            roadside_inv_vector_field=((inv_view_distance) * num_ref_point, 0, 2),
            laneline_inv_vector_field=((inv_view_distance) * num_ref_point, 0, 2),
            roadside_inv_length=(1, 0, 1),
            laneline_inv_length=(1, 0, 1),
        ),
        num_classes=num_lane_classes,
        with_break_point=False,
        hm_idx=2, # was 2,
        mask_idx=0,
        proposal_heatmap_thr=proposal_heatmap_thr,
        range_method=range_method,
        expand=1,
        with_start_point_off=True,
        with_start_point_feat_group=True,
        with_nms_weight=True,
        norm_cfg=norm_cfg,
        v4_simplify=True,
    ),
    lane_loss=dict(
        type="FieldLaneLoss",
        weights=loss_weights,
        property_group=[13, 6, 6],
    ),
    trls_bbox_head=dict(
        type='YOLOXHead',
        num_classes=5,
        in_channels=256,
        feat_channels=256,
        stacked_convs=2,
        strides=(8, 16, 32),
        use_depthwise=False,
        norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg=dict(type='Swish'),
        loss_cls=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0),
        loss_bbox=dict(
            type='mmdet.IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0),
        loss_obj=dict(
            type='mmdet.CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0),
        loss_l1=dict(type='mmdet.L1Loss', reduction='sum', loss_weight=1.0)),
    
    train_cfg=dict(
        allowed_border=0,
        code_weight=[1.0, 1.0, 0.2, 1.0, 1.0, 1.0, 1.0, 0.05, 0.05],
        pos_weight=-1,
        debug=False,
        out_scale=mask_down_scale,
        assigner=dict(type='mmdet.SimOTAAssigner', center_radius=2.5, iou_calculator=dict(type='mmdet.BboxOverlaps2D'))),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=True,
        nms_pre=1000,
        nms_thr=0.5,
        score_thr=0.1,
        min_bbox_size=0,
        max_per_img=200,
        out_scale=mask_down_scale,
        nms=dict(type='nms', iou_threshold=0.45, class_agnostic = True)))