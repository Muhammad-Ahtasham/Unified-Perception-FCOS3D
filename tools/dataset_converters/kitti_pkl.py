import os
from os import path as osp
import mmengine
import numpy as np
from mmengine import load

pcdClass_names = ['Pedestrian', 'Cyclist', 'Vehicle', 'Misc']
pcdClass_order = [0, 1, 2, 3]
pcdCategories = dict(zip(pcdClass_names, pcdClass_order))

intrinsics = {
    'Camera_8': np.array([[1170.335979672321, 0, 957.0745338763222, 0],
                           [0, 1168.528989041779, 543.629582572989, 0],
                           [0, 0, 1.0, 0],
                           [0, 0, 0, 1.0]]),
    'Camera_9': np.array([[1189.31845001355, 0, 955.5356539029113, 0],
                           [0, 1177.634760397943, 523.2834855190621, 0],
                           [0, 0, 1.0, 0],
                           [0, 0, 0, 1.0]]),
    'Camera_10': np.array([[1028.444778264072, 0, 979.6271003014916, 0],
                           [0, 1020.304846062392, 550.5253537353854, 0],
                           [0, 0, 1.0, 0],
                           [0, 0, 0, 1.0]]),
    'Camera_11': np.array([[1126.378297306273, 0, 976.8474828832989, 0],
                           [0, 1119.776384465647, 564.2579923417244, 0],
                           [0, 0, 1.0, 0],
                           [0, 0, 0, 1.0]])
                }

extrinsics = {
    'Camera_8': np.array([[-0.0241561, 0.999466, 0.0219908, -0.604871],
                          [-0.99969, -0.0240178, -0.00653237, -0.0779449],
                          [-0.00600074, -0.0221418, 0.999736, 0.283145],
                          [0, 0, 0, 1]]),
    'Camera_9': np.array([[-0.0549339, 0.934659, -0.351272, 0.650412],
                          [-0.995492, -0.0785105, -0.0532186, -1.19887],
                          [-0.0773199, 0.346766, 0.93476, 1.00866],
                          [0, 0, 0, 1]]),
    'Camera_10': np.array([[0.00742267, 0.999972, -0.00132157, 0.00411712],
                           [-0.999322, 0.00746545, 0.036065, -0.166229],
                           [0.0360738, 0.00105299, 0.999348, 0.10421],
                           [0, 0, 0, 1]]),
    'Camera_11': np.array([[0.015703, 0.932397, 0.361094, -0.661901],
                           [-0.999816, 0.0106474, 0.0159866, -0.976179],
                           [0.0110611, -0.361278, 0.932393, 0.871379],
                           [0, 0, 0, 1]])
            }

def create_custom_dataset_infos(root_path):
    train_infos, val_infos = _fill_trainval_infos(root_path)
    metainfo = {
        'categories': pcdCategories,
        'dataset': 'custom_dataset',
        'info_version': 1.0,
    }

    if train_infos is not None:
        data = dict(data_list=train_infos, metainfo=metainfo)
        info_path = osp.join(root_path, 'kitti_infos_train.pkl')
        mmengine.dump(data, info_path)

    if val_infos is not None:
        data['data_list'] = val_infos
        info_val_path = osp.join(root_path, 'kitti_infos_val.pkl')
        mmengine.dump(data, info_val_path)

        info_path = osp.join(root_path, 'kitti_infos_train.pkl')
        mmengine.dump(data, info_path)


# Use according to the content of the dataset
def add_difficulty_to_annos(bbox, occlusion, truncation):
    min_height = [40, 25,
                  25]  # minimum height for evaluated groundtruth/detections
    max_occlusion = [
        0, 1, 2
    ]  # maximum occlusion level of the groundtruth used for evaluation
    max_trunc = [
        0.15, 0.3, 0.5
    ]  # maximum truncation level of the groundtruth used for evaluation
    height = bbox[3] - bbox[1]
    diff = 0
    easy_mask = np.ones((1,), dtype=bool)
    moderate_mask = np.ones((1,), dtype=bool)
    hard_mask = np.ones((1,), dtype=bool)

    if occlusion > max_occlusion[0] or truncation > max_trunc[0]:
        easy_mask = False
    if occlusion > max_occlusion[1] or truncation > max_trunc[1]:
        moderate_mask = False
    if occlusion > max_occlusion[2] or truncation > max_trunc[2]:
        hard_mask = False

    is_easy = easy_mask
    is_moderate = np.logical_xor(easy_mask, moderate_mask)
    is_hard = np.logical_xor(hard_mask, moderate_mask)

    if is_easy:
        diff = 0
    elif is_moderate:
        diff = 1
    elif is_hard:
        diff = 2
    else:
        diff = -1

    return diff


def _fill_trainval_infos(root_path):
    train_infos = []
    val_infos = []
    train_set = os.path.join(root_path, "ImageSets", "train.txt")
    val_set = os.path.join(root_path, "ImageSets", "val.txt")
    train_dict, val_dict = set(), set()
    with open(train_set) as f:
        for ann in f.readlines():
            ann = ann.strip('\n')
            train_dict.add(ann)
    with open(val_set) as f:
        for ann in f.readlines():
            ann = ann.strip('\n')
            val_dict.add(ann)

    totalPoints = os.listdir(root_path + '/images')
    for i in range(len(totalPoints)):

        file_name = totalPoints[i][:-4]
        img_path = root_path + '/images/' + file_name + '.jpg'
        label_path = root_path + '/labels/' + file_name + '.txt'
        mmengine.check_file_exist(img_path)
        mmengine.check_file_exist(label_path)
        info = {
            'sample_idx': i,
            'lidar_points': dict(),
            'images': dict(),
            'instances': [],
            'cam_instances': dict(),
        }

        cameras = [
            'Camera_8', 'Camera_9', 'Camera_10', 'Camera_11',
        ]

        for cam_name in cameras:
            if cam_name in file_name:
                if 'CAM2' not in info['images']:
                    info['images']['CAM2'] = dict()
                    info['cam_instances']['CAM2'] = []
                cam_path = root_path + '/images/' + file_name + '.jpg'
                info['images']['CAM2']['img_path'] = cam_path
                info['images']['CAM2']['height'] = 1080
                info['images']['CAM2']['width'] = 1920
                info['images']['CAM2']['cam2img'] = intrinsics[cam_name] #intrinsics
                info['images']['CAM2']['lidar2cam'] = extrinsics[cam_name]#extrinsics
                info['images']['CAM2']['lidar2img'] = info['images']['CAM2']['cam2img'] @ info['images']['CAM2']['lidar2cam']
            info['images']['R0_rect'] = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
        for cam_name in cameras:
            if cam_name in file_name:
                with open(label_path, 'r', encoding='utf-8') as f:
                    for ann in f.readlines():
                        ann = ann.strip('\n')
                        ann = ann.split()
                        if len(ann):
                            # instances
                            info['instances'].append(dict())
                            info['instances'][-1]['bbox'] = [float(ann[4]), float(ann[5]), float(ann[6]), float(ann[7])]
                            info['instances'][-1]['bbox_label'] = pcdCategories[ann[0]]
                            info['instances'][-1]['bbox_3d'] = [float(ann[11]), float(ann[12]), float(ann[13]),
                                                                             float(ann[10]), float(ann[8]), float(ann[9]),
                                                                             float(ann[14])]
                            info['instances'][-1]['bbox_label_3d'] = pcdCategories[ann[0]]
                            info['instances'][-1][
                                'num_lidar_pts'] = None  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['alpha'] = float(ann[3])
                            info['instances'][-1]['occluded'] = int(float(ann[2]))
                            info['instances'][-1]['truncated'] = int(float(ann[1]))
                            info['instances'][-1]['difficulty'] = int(float(ann[2])) if int(float(ann[2])) < 2 else 2
                            info['instances'][-1]['depth'] = 0  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['center_2d'] = [float(ann[15]), float(ann[16])] # If there is no need to use it, you can use None instead
                            info['instances'][-1]['group_id'] = None  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['index'] = None  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['score'] = 1
                            # cam_instances
                            info['cam_instances']['CAM2'].append(dict())
                            info['cam_instances']['CAM2'][-1]['bbox'] = [float(ann[4]), float(ann[5]), float(ann[6]),
                                                                          float(ann[7])]
                            info['cam_instances']['CAM2'][-1]['bbox_label'] = pcdCategories[ann[0]]
                            info['cam_instances']['CAM2'][-1]['bbox_3d'] = [float(ann[11]), float(ann[12]), float(ann[13]),
                                                                             float(ann[10]), float(ann[8]), float(ann[9]),
                                                                             float(ann[14])]
                            info['cam_instances']['CAM2'][-1]['bbox_label_3d'] = pcdCategories[ann[0]]
                            info['cam_instances']['CAM2'][-1]['bbox_3d_isvalid'] = True
                            info['cam_instances']['CAM2'][-1][
                                'velocity'] = 0  # If there is no need to use it, you can use None instead
                            info['cam_instances']['CAM2'][-1][
                                'center_2d'] = [float(ann[15]), float(ann[16])]  # If there is no need to use it, you can use None instead
                            info['cam_instances']['CAM2'][-1][
                                'depth'] = 1  # If there is no need to use it, you can use None instead


        if file_name in train_dict:
            train_infos.append(info)
        else:
            val_infos.append(info)

    return train_infos, val_infos


if __name__ == '__main__':
    root_path = "data/kitti"
    create_custom_dataset_infos(root_path)

    info_file = load(r"data/kitti/kitti_infos_train.pkl")
    print(info_file)

