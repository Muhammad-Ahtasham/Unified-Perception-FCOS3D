_base_ = [
    '../../_base_/datasets/kitti_mono3d_nuscenes_multihead.py', '../../_base_/models/fcos3d_multihead.py',
    '../../_base_/schedules/mmdet-schedule-1x.py', '../../_base_/default_runtime.py'
]

#lane head related configs
ignore_lane_head = False
ceph_cfg = ""
compose_params = dict(bboxes=False, keypoints=False if ignore_lane_head else True, masks=False if ignore_lane_head else True)
img_scale = (int(1600), int(900))
# img_scale = (int(864), int(512))
h_crop = (0, int(896))

mask_down_scale = 8 # 8 for fpn start_level=1, 4 for fpn start_level=0
hm_down_scale = 32 # 32 for fpn start_level=1, 16 for fpn start_level=0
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
            "LANE_MARKING",
        ],
        "lane_color": [
            "NO_LANE",
            "WHITE",
        ],
        "roadside": [
            "NO_SIDE",
            "ROAD_SIDE",
        ],
    },
)

post_processor = dict(
    key_points_size_thr=1,  # Very low threshold
    side_key_points_size_thr=1,  # Very low threshold
    range_method=range_method,
    cls_method="row_att",
    with_breakpoints=True,
    breakpoints_thr=0.01,  # Very low threshold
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
    th_len=[1, 1],  # Very low threshold
    momentum_score_thr=[0.01, 0.01],  # Very low threshold
    v4_simplify=True,
    mask_ignores=0,
    th_dp_radius_laneline=2,
    th_dp_radius_roadside=9,
    sort_key={
        "all": ["d,y,x,s", "d,y,x,s"],
    },
    num_forward_point=1,
    momentum=0.6,
    gather_x_th=0.1,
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
        # dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False),
        dcn=None,
        # stage_with_dcn=(False, False, True, True)),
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
            'tlr_info', 'img', 'lane_infos', 'gt_bboxes', 'gt_bboxes_labels', 'attr_labels',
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
    dict(type='mmdet.Resize', scale_factor=1.0),
    dict(type='Pack3DDetInputs', keys=['img', 'lane_infos'])
]
train_dataloader = dict(batch_size=4, num_workers=2, dataset=dict(pipeline=train_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=test_pipeline))

default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=1, by_epoch=True, max_keep_ckpts=2))
find_unused_parameters=True