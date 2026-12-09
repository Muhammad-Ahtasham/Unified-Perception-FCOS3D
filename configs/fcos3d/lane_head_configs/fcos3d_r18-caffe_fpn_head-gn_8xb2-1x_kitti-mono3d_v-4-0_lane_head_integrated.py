_base_ = [
    '../../_base_/datasets/kitti-mono3d_lane_head_integrated.py', '../../_base_/models/fcos3d_res18_nodcn_lane_head_integrated.py',
    '../../_base_/schedules/mmdet-schedule-1x_lane_head_integrated.py', '../../_base_/default_runtime_lane_head_integrated.py'
]

#lane head related configs
ignore_lane_head = False
ceph_cfg = ""
compose_params = dict(bboxes=False, keypoints=False if ignore_lane_head else True, masks=False if ignore_lane_head else True)
img_scale = (int(1920), int(1080))
h_crop = (0, int(1920))

mask_down_scale = 8
hm_down_scale = 32
line_width = 4  #todo: increase line_width for high res maps?
radius = 3      #todo: increase radius for high res maps?
max_mask_sample = 4
inv_view_distance = 5
num_ref_point = 2
range_method = "field"
view_distance = 5
length_scale = 0
field_scale = None
laneline_indices = dict(
    length=27,
    offset=29,
    field=30,
    view=(33, 33 + view_distance - 1),
)
roadside_indices = dict(
    length=28,
    offset=31,
    field=32,
    view=(33 + (view_distance - 1), 33 + 2 * (view_distance - 1)),
)
gt_indices = dict(
    offset=(0, num_ref_point),
    field=(num_ref_point, 2 * num_ref_point),
    length=2 * num_ref_point,
    weight=(1 + 2 * num_ref_point, 1 + 2 * num_ref_point + 1 + (view_distance + 1) * num_ref_point),
    view=(3 + (view_distance + 1) * num_ref_point, 3 + 2 * view_distance * num_ref_point),
)

num_lane_classes = 2
categories = dict(
    group=["lane_type", "lane_color", "roadside"],
    attr={
        "lane_type": [
            "NO_LANE",
            "OTHER_LANE_TYPE",
            "SOLID_LANE",
            "DASHED_LANE",
            "SHORT_THICK_DASHED_LANE",
            "SPLIT_LANE",
            "MERGE_LANE",
            "LEFT_DASHED_RIGHT_SOLID",
            "LEFT_SOLID_RIGHT_DASHED",
            "DOUBLE_SOLID",
            "DOUBLE_DASHED",
            "FISHBONE_SOLID",
            "FISHBONE_DASHED",
        ],
        "lane_color": [
            "NO_LANE",
            "OTHER_LANE_COLOR",
            "WHITE",
            "YELLOW",
            "ORANGE",
            "BLUE",
        ],
        "roadside": [
            "NO_SIDE",
            "ROAD_CURB_EDGE",
            "FENCE_EDGE",
            "WALL_EDGE_OR_PLANT_EDGE",
            "MOVABLE_EDGE",
            "OTHER_EDGE",
        ],
    },
)

post_processor = dict(
    key_points_size_thr=35,
    side_key_points_size_thr=35,
    range_method=range_method,
    cls_method="row_att",
    with_breakpoints=True,
    breakpoints_thr=0.6,
    range_thr=0,
    range_continue_tole=0,
    use_offset=True,
    nms_thr=0.0,
    categories=categories,
    laneline_indices=laneline_indices,
    roadside_indices=roadside_indices,
    mask_upsample_rate=4,
    num_row_ref_point=num_ref_point,
    inv_view_distance=inv_view_distance,
    length_scale=length_scale,
    field_scale=field_scale,
    with_hm=True,
    mask_sigma=0.5,
    mask_max_thr=0.0,
    th_len=10,
    v4_simplify=True,
    mask_ignores=30
)

# model settings
model = dict(
    ignore_lane_head=ignore_lane_head,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=[103.530, 116.280, 123.675],
        std=[1.0, 1.0, 1.0],
        bgr_to_rgb=False,
        pad_size_divisor=32),
    backbone=dict(
        dcn=None,
        stage_with_dcn=(False, False, False, False)),
        post_processor=post_processor,
        gt_indices=gt_indices)

backend_args = None

train_al_pipeline = [
    dict(type='Compose', params=compose_params),
    dict(type='Resize', height=h_crop[1] - h_crop[0], width=img_scale[0], p=1)
]

test_al_pipeline = [
    dict(type='Compose', params=compose_params),
    dict(type='Resize', height=h_crop[1] - h_crop[0], width=img_scale[0], p=1)
]

train_pipeline = [
    dict(type="LoadLanes", ceph_cfg=ceph_cfg, roi_method="crop", ignore_lane_head=ignore_lane_head),
    # dict(type='LoadImageFromFileMono3D', backend_args=backend_args),
    dict(type='LoadImageFromFileMono3D'),
    dict(type="Alaug", transforms=train_al_pipeline),
    dict(
        type='LoadAnnotations3D',
        with_bbox=True,
        with_label=True,
        with_attr_label=False,
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox_depth=True),
    # Resize moved to train_al_pipeline
    # dict(type='mmdet.Resize', scale=(1920, 1080), keep_ratio=True),
    dict(type="CollectBilateralFiledLane",
         down_scale=mask_down_scale,
         hm_down_scale=hm_down_scale,
         property_down_rate=4,
         num_drop_remote_point=0,
         num_start_rows=3,
         bg_weight=0.01,
         soft_weight_len_alpha=0.5,
         soft_weight_off_alpha=0.5,
         soft_weight_x=True,
         soft_weight_y=True,
         draw_r=4,
         num_ref_point=num_ref_point,
         inv_view_distance=inv_view_distance,
         max_mask_sample=max_mask_sample,
         line_width=line_width,
         radius=radius,
         interval=5,
         filter_pts=1,
         endpoint="down",),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'img', 'lane_infos', 'gt_bboxes', 'gt_bboxes_labels', 'attr_labels',
            'gt_bboxes_3d', 'gt_labels_3d', 'centers_2d', 'depths'
        ]),
]
test_pipeline = [
    dict(type="LoadLanes", ceph_cfg=ceph_cfg, roi_method="crop", ignore_lane_head=ignore_lane_head),
    dict(type='LoadImageFromFileMono3D'),
    dict(type="Alaug", transforms=test_al_pipeline),
    dict(
        type="CollectLkdClsLane",
        down_scale=mask_down_scale,
        hm_down_scale=hm_down_scale,
        radius=radius,
    ),
    # dict(type='mmdet.Resize', scale_factor=1.0),
    dict(type='Pack3DDetInputs', keys=['img', 'lane_infos'])
]

train_dataloader = dict(
    batch_size=3, num_workers=2, dataset=dict(pipeline=train_pipeline))
test_dataloader = dict(batch_size=8, num_workers=4, dataset=dict(pipeline=test_pipeline))
val_dataloader = dict(batch_size=8, num_workers=4, dataset=dict(pipeline=test_pipeline))

default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, by_epoch=True, max_keep_ckpts=2))
