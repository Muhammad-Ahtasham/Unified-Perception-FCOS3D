ignore_lane_head = False
tlr_metric = False
dataset_type = 'KittiDataset'
data_root = 'data/kitti/'
class_names = ['car', 'truck', 'cycle', 'pedestrian','barrier']
tlr_class_names = [ 'red', 'green', 'yellow',  'off', "unclear"]

input_modality = dict(use_lidar=False, use_camera=True)
metainfo = dict(classes=class_names)

backend_args = None

#lane head related configs
camera_roi = dict(
    front_fov30=dict(t=0, b=1, l=0, r=1),
    front_fov120=dict(t=0, b=1, l=0, r=1),)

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
#__________________________________________________Model02 paths________________________________________________________
# train_ann_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_condlane_train.json"
# train_img_prefix = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/"
# val_ann_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_condlane_train.json"
# val_img_prefix = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/"
# kitti_train_ann_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl"
# kitti_val_ann_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/fusion_model_2K_val_set.pkl"
#_________________________________________________Volcano paths_________________________________________________________
train_ann_file = "/SoftwareMotion/camera-data/farquleet/condlane_data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_condlane_train.json"
train_img_prefix = "/SoftwareMotion/camera-data/farquleet/condlane_data/nuscenes_v1.0_trainval_for_condlane_train/"
val_ann_file = "/SoftwareMotion/camera-data/farquleet/condlane_data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_condlane_train.json"
val_img_prefix = "/SoftwareMotion/camera-data/farquleet/condlane_data/nuscenes_v1.0_trainval_for_condlane_train/"
#----------------- need to reduce the dataset classes for object head---------------------
kitti_train_ann_file = "/SoftwareMotion/swmotion-user-data/kimia.kamiyab/main/mmdetection3d/object_lane_tlr_nuscenes_56k_filtered_2.pkl"
kitti_val_ann_file = 'data/nuscenes_infos_val_mini_kitti_5class.pkl' #'/SoftwareMotion/swmotion-user-data/kimia.kamiyab/main/mmdetection3d/object_lane_tlr_nuscenes_56k_filtered_2.pkl'

train_pipeline = [
    dict(type='LoadImageFromFileMono3D', backend_args=backend_args),
    dict(
        type='LoadAnnotations3D',
        with_bbox=True,
        with_label=True,
        with_attr_label=False,
        with_bbox_3d=True,
        with_label_3d=True,
        with_bbox_depth=True),
    dict(
        type='Pack3DDetInputs',
        keys=[
            'tlr_info','img', 'gt_bboxes', 'gt_bboxes_labels', 'gt_bboxes_3d',
            'gt_labels_3d', 'centers_2d', 'depths'
        ]),
]
test_pipeline = [
    dict(type='LoadImageFromFileMono3D', backend_args=backend_args),
    dict(type='Pack3DDetInputs', keys=['img'])
]
eval_pipeline = [
    dict(type='LoadImageFromFileMono3D', backend_args=backend_args),
    dict(type='Pack3DDetInputs', keys=['img'])
]

train_dataloader = dict(
    batch_size=2,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file=kitti_train_ann_file,
        data_prefix=dict(img=''),
        pipeline=train_pipeline,
        modality=input_modality,
        load_type='fov_image_based',
        test_mode=False,
        metainfo=metainfo,
        # we use box_type_3d='Camera' in monocular 3d
        # detection task
        box_type_3d='Camera',
        backend_args=backend_args,
        
        #lane head related configs
        blacklists=[],
        camera_roi=camera_roi,
        lane_ann_file=train_ann_file,
        img_prefix=train_img_prefix,
        break_point_range=(0, 1),
        ))

val_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img=''),
        ann_file=kitti_val_ann_file,
        pipeline=test_pipeline,
        modality=input_modality,
        load_type='fov_image_based',
        metainfo=metainfo,
        test_mode=True,
        box_type_3d='Camera',
        backend_args=backend_args,

        #lane head related configs
        blacklists=[],
        camera_roi=camera_roi,
        lane_ann_file=val_ann_file,
        img_prefix=val_img_prefix,
        categories=categories,
        camera_filter=True,
        break_point_range=(0, 1),

        ))


test_dataloader = val_dataloader

if not ignore_lane_head:
    val_evaluator = [
        dict(
            type='KittiMetric',
            # ann_file=data_root + 'kitti_infos_val.pkl',
            ann_file=kitti_val_ann_file,
            metric='bbox',
            backend_args=backend_args),
        dict(
            type='KittiLaneMetric',
            categories=categories,
            out_dir='./work_dirs_test/condlane_one_stage',
            visualize=True,
            # mode = 'joint-mono',#use it for joint visualization
            ),
            dict(
            type='TRLSMetric',
            classwise= True,
            ann_file=kitti_val_ann_file,
            metric='bbox',
            num_classes = len(tlr_class_names),
            class_names = tlr_class_names,
            backend_args=backend_args
        )
    ]

elif ignore_lane_head:
    val_evaluator = [
        dict(
            type='KittiMetric',
            # ann_file=data_root + 'kitti_infos_val.pkl',
            # ann_file='/home/owais.tahir/data/kitti_dummy_data/kitti_condlane_jac_test.pkl',
            ann_file=kitti_val_ann_file,
            metric='bbox',
            backend_args=backend_args)
    ]    

if tlr_metric:
    val_evaluator = dict(
        type='TRLSMetric',
        classwise= True,
        ann_file=kitti_val_ann_file,
        metric='bbox',
        num_classes = len(tlr_class_names),
        class_names = tlr_class_names,
        backend_args=backend_args
    )


test_evaluator = val_evaluator

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer')