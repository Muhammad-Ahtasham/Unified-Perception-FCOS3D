import os
import json
import shutil
import numpy as np
from os import path as osp
import mmengine
from mmengine import load

camera_lidar_mapping = {
    "8": "lidar_front",
    "9": "lidar_front4",
    "10": "lidar_front2",
    "11": "lidar_front3"
}
cars=['Vehicle.SUV', 
'Vehicle.Car', 
 'Vehicle.PickupCar',
 'Vehicle.Electric-cruiser',
 'Vehicle.OtherVehicle',
 'Vehicle.MPV'
 ]
trucks=['Vehicle.Trailer', 
'Vehicle.Engineering-Vehicle', 
'Vehicle.SmallTruck', 
'Vehicle.Truck', 
'Vehicle.Bus', 
'Vehicle.PickupCar',
'Vehicle.Trailer-head',
'Vehicle.smallbus'
]
pcdClass_names_3 = ['Pedestrian', 'Cyclist', 'Vehicle']
pcdClass_order_3 = [0, 1, 2]

pcdClass_names_4 = ['Pedestrian', 'Cyclist', 'Vehicle', 'Misc']
pcdClass_order_4 = [0, 1, 2, 3]

pcdClass_names_5 = ['Pedestrian', 'Cyclist', 'Vehicle-Car', 'Vehicle-Truck', 'Misc']
pcdClass_order_5 = [0, 1, 2, 3, 4]

pcdCategories_3 = dict(zip(pcdClass_names_3, pcdClass_order_3))
pcdCategories_4 = dict(zip(pcdClass_names_4, pcdClass_order_4))
pcdCategories_5 = dict(zip(pcdClass_names_5, pcdClass_order_5))

cameras = [
    'Camera_8', 'Camera_9', 'Camera_10', 'Camera_11',
]
intrinsics_3d = {
    'Camera_8': np.array([[1170.335979672321, 0, 957.0745338763222],
                          [0, 1168.528989041779, 543.629582572989],
                          [0, 0, 1]]),
    'Camera_9': np.array([[1189.31845001355, 0, 955.5356539029113],
                          [0, 1177.634760397943, 523.2834855190621],
                          [0, 0, 1]]),
    'Camera_10': np.array([[1028.444778264072, 0, 979.6271003014916],
                           [0, 1020.304846062392, 550.5253537353854],
                           [0, 0, 1]]),
    'Camera_11': np.array([[1126.378297306273, 0, 976.8474828832989],
                           [0, 1119.776384465647, 564.2579923417244],
                           [0, 0, 1]]),
}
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


def clear_directory(directory_path):
    """Clears the contents of a directory."""
    if os.listdir(kitti_directory):  # Checks if the directory is not empty
        for filename in os.listdir(kitti_directory):
            file_path = os.path.join(kitti_directory, filename)
            if os.path.isdir(file_path):  # Remove subdirectory
                shutil.rmtree(file_path)
            else:  # Remove file
                os.remove(file_path)


def create_directories(base_dir, sub_dirs):
    """Creates necessary directories if they do not exist."""
    for sub_dir in sub_dirs:
        path = os.path.join(base_dir, sub_dir)
        if not os.path.exists(path):
            os.makedirs(path)


def process_files(data_directory,num_classes):

    files = os.listdir(data_directory)

    file_groups = {}
    for file in files:
        prefix = file.split('.')[0] + '.' + file.split('.')[1]
        for cam_id in camera_lidar_mapping:
            cam_prefix = prefix + '.Camera_' + cam_id + '.' + file.split('.')[-3]
            lidar_prefix = prefix + '.innovusion_' + camera_lidar_mapping[cam_id] + '.' + file.split('.')[-3]
            if cam_prefix not in file_groups:
                file_groups[cam_prefix] = []
            if cam_prefix in file or lidar_prefix in file:
                file_groups[cam_prefix].append(file)

    # Now loop through the file groups and process the corresponding files
    for prefix, file_list in file_groups.items():
        bbox2d_file = None
        bbox3d_file = None
        base_image_path= None
        for file in file_list:
            # Identify the 3D bounding box file by looking for 'image' in the name
            # if file.startswith(f"{prefix}") and file.endswith('.json'):
            #     bbox2d_file = os.path.join(data_directory, file)
            # Identify the 3D bounding box file by checking it starts with the prefix and does not contain 'image'
            if 'lidar' in file and file.endswith('.json'):
                bbox3d_file = os.path.join(data_directory, file)
            # Check for image file extensions
            elif file.endswith('.png') or file.endswith('.jpg') or file.endswith('.jpeg'):
                dest_image_path = os.path.join(kitti_directory, 'images', file)
                base_image_path = os.path.join(data_directory, file)
                txt = file.split('.jpg')[0] + '.txt'
                txt_file = os.path.join(kitti_directory, 'labels', txt)

        # Debugging - check if the files are correctly identified
        # print(f"Image file: {base_image_path}")

        if not (bbox3d_file and base_image_path):
            print(f"Skipping {prefix} due to missing files.")
            continue

        shutil.copy(base_image_path, dest_image_path)

        # Load the 2D and 3D bounding box data
        save_label(bbox3d_file, txt_file,num_classes)

        print(f"New txt file saved as {base_image_path}")


# Function to load bounding boxes from txt files
def save_label(bbox3d_file, txt_file, classes):
    if classes == 3:
        pcdClass_names = pcdClass_names_3
    elif classes == 4:
        pcdClass_names = pcdClass_names_4

    elif classes == 5:
        pcdClass_names = pcdClass_names_4

    cam_name = next((cam for cam in cameras if cam in txt_file), None)

    try:
        with open(bbox3d_file, 'r') as f:
            data_3d = json.load(f)
            if len(data_3d) != 0:
                with open(txt_file, 'w') as t:
                    for each_3d in data_3d:
                        if each_3d['category'].split('.')[0] in pcdClass_names:
                            curclass = each_3d['category'].split('.')[0]
                        # if True:
                            each_3d["coordinate"] = [float(x) for x in each_3d["coordinate"]]
                            each_3d["size"] = [float(x) for x in each_3d["size"]]
                            each_3d["rotation"] = [float(x) for x in each_3d["rotation"]]
                            bbox_2d = project_3d_to_2d(each_3d['coordinate'], each_3d["size"],
                                                       np.array(intrinsics_3d[cam_name]))
                            center = center_calculation(bbox_2d)
                            # breakpoint()
                            if classes == 5:
                                if each_3d['category'] in cars:
                                    # length = bbox_2d[3] - bbox_2d[1]
                                    curclass = 'Vehicle-Car'
                                elif each_3d['category'] in trucks:
                                        curclass = 'Vehicle-Truck'
                                else:
                                    if each_3d['category'].split('.')[0] =="Vehicle":
                                        breakpoint()

                            kitti_line = (
                                f"{curclass} "
                                f"{each_3d['Truncation']} "
                                f"{each_3d['Occlusion']} "
                                f"{calculate_alpha(each_3d['rotation'][1], each_3d['coordinate'][0], each_3d['coordinate'][2])} "
                                f"{bbox_2d[0]} {bbox_2d[1]} {bbox_2d[2]} {bbox_2d[3]} "
                                f"{each_3d['size'][1]} {each_3d['size'][2]} {each_3d['size'][0]} "  # h,w,l
                                f"{each_3d['coordinate'][0]} {each_3d['coordinate'][1]} {each_3d['coordinate'][2]} "
                                f"{each_3d['rotation'][1]} "
                                f"{center[0]} {center[1]}\n"
                            )
                            t.write(kitti_line)
                        else:
                            os.remove(txt_file)

    except Exception as e:
        print(f"Error reading bounding box file {bbox3d_file}: {e}")


def project_3d_to_2d(center, size, intrinsic_matrix):
    """
    Project 3D bounding box corners onto the 2D image plane.
    Args:
        center (numpy.ndarray): 3D center of the bounding box (X, Y, Z).
        size (numpy.ndarray): Dimensions of the bounding box (length, height, width).
        intrinsic_matrix (numpy.ndarray): Camera intrinsic matrix.
    Returns:
        numpy.ndarray: Array of 2D bounding box coordinates [x_min, y_min, x_max, y_max].
    """
    # Compute the eight corners of the 3D bounding box
    l, h, w = [dim / 2 for dim in size]  # Half-length, height, and width
    l = l / 2
    corners_3d = np.array([
        [center[0] - l, center[1] - h, center[2] - w],
        [center[0] - l, center[1] - h, center[2] + w],
        [center[0] - l, center[1] + h, center[2] - w],
        [center[0] - l, center[1] + h, center[2] + w],
        [center[0] + l, center[1] - h, center[2] - w],
        [center[0] + l, center[1] - h, center[2] + w],
        [center[0] + l, center[1] + h, center[2] - w],
        [center[0] + l, center[1] + h, center[2] + w]
    ])

    # Project the 3D corners onto the 2D image plane
    corners_2d = intrinsic_matrix @ corners_3d.T
    corners_2d = corners_2d[:2, :] / corners_2d[2, :]  # Normalize by Z

    # Compute the 2D bounding box from the projected corners
    x_min, y_min = np.min(corners_2d, axis=1)
    x_max, y_max = np.max(corners_2d, axis=1)

    return np.array([x_min, y_min, x_max, y_max])


def center_calculation(bbox_2d):
    center = [0, 0]
    w = bbox_2d[0] - bbox_2d[2]
    l = bbox_2d[1] - bbox_2d[3]
    center[0] = float(bbox_2d[0] - w / 2)
    center[1] = float(bbox_2d[1] - l / 2)
    return center


def calculate_alpha(yaw, x, z):
    """
    Calculate the alpha (observation angle) based on yaw and the object's position (x, z).

    Parameters:
        yaw (float): The yaw angle of the object in radians.
        x (float): The x-coordinate of the object's position in the camera coordinate system.
        z (float): The z-coordinate of the object's position in the camera coordinate system.

    Returns:
        float: The calculated alpha angle in radians.
    """
    alpha = yaw - np.arctan2(x, z)
    # Normalize alpha to be within [-pi, pi]
    alpha = np.arctan2(np.sin(alpha), np.cos(alpha))
    return alpha


def create_custom_dataset_infos(root_path, val_percent,classes):
    if classes == 3:
        pcdCategories = pcdCategories_3
    elif classes == 4:
        pcdCategories = pcdCategories_4

    elif classes == 5:
        pcdCategories = pcdCategories_5

    metainfo = {
        'categories': pcdCategories,
        'dataset': 'custom_dataset',
        'info_version': 1.0,
    }
    train_infos, val_infos = _fill_trainval_infos(root_path, val_percent,pcdCategories)

    print('metainf:\n', metainfo)
    if train_infos is not None:
        data = dict(data_list=train_infos, metainfo=metainfo)
        info_path = osp.join(root_path, 'kitti_infos_train.pkl')
        mmengine.dump(data, info_path)

    if val_infos is not None:
        data['data_list'] = val_infos
        info_val_path = osp.join(root_path, 'kitti_infos_val.pkl')
        mmengine.dump(data, info_val_path)

        # info_path = osp.join(root_path, 'kitti_infos_val.pkl')
        # mmengine.dump(data, info_path)

    print('val and train pkl saved in:\n', info_val_path, '\n', info_path)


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


def _fill_trainval_infos(root_path, val_percent, pcdCategories):
    train_infos = []
    val_infos = []
    # train_set = os.path.join(root_path, "ImageSets", "train.txt")
    # val_set = os.path.join(root_path, "ImageSets", "val.txt")
    train_dict, val_dict = set(), set()

    # with open(train_set) as f:
    #     for ann in f.readlines():
    #         ann = ann.strip('\n')
    #         train_dict.add(ann)
    # with open(val_set) as f:
    #     for ann in f.readlines():
    #         ann = ann.strip('\n')
    #         val_dict.add(ann)

    totalPoints = os.listdir(root_path + '/images')
    print('total data:', len(totalPoints))
    images = [f for f in os.listdir(os.path.join(root_path, 'images'))]
    i = 0
    for file in images:
        i += 1
        image_name = file.split('\\')[-1]

        if i == val_percent:
            val_dict.add(image_name)
            i = 0
        else:
            train_dict.add(image_name)
    for i in range(len(totalPoints)):
        file_name = totalPoints[i][:-4]
        img_path = root_path + '/images/' + file_name + '.jpg'
        label_path = root_path + '/labels/' + file_name + '.txt'

        if not osp.isfile(label_path) or not osp.isfile(img_path):
            continue
        info = {
            'sample_idx': i,
            'lidar_points': dict(),
            'images': dict(),
            'instances': [],
            'cam_instances': dict(),
        }
        for cam_name in cameras:
            if cam_name in file_name:
                if 'CAM2' not in info['images']:
                    info['images']['CAM2'] = dict()
                    info['cam_instances']['CAM2'] = []
                cam_path = root_path + '/images/' + file_name + '.jpg'
                info['images']['CAM2']['img_path'] = cam_path
                info['images']['CAM2']['height'] = 1080
                info['images']['CAM2']['width'] = 1920
                info['images']['CAM2']['cam2img'] = intrinsics[cam_name]  # intrinsics
                info['images']['CAM2']['lidar2cam'] = extrinsics[cam_name]  # extrinsics
                info['images']['CAM2']['lidar2img'] = info['images']['CAM2']['cam2img'] @ info['images']['CAM2'][
                    'lidar2cam']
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
                            info['cam_instances']['CAM2'].append(dict())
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
                            info['instances'][-1][
                                'depth'] = float(ann[13])  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['center_2d'] = [float(ann[15]), float(
                                ann[16])]  # If there is no need to use it, you can use None instead
                            info['instances'][-1][
                                'group_id'] = None  # If there is no need to use it, you can use None instead
                            info['instances'][-1][
                                'index'] = None  # If there is no need to use it, you can use None instead
                            info['instances'][-1]['score'] = 1
                            # cam_instances

                            info['cam_instances']['CAM2'][-1]['bbox'] = [float(ann[4]), float(ann[5]), float(ann[6]),
                                                                         float(ann[7])]
                            info['cam_instances']['CAM2'][-1]['bbox_label'] = pcdCategories[ann[0]]
                            info['cam_instances']['CAM2'][-1]['bbox_3d'] = [float(ann[11]), float(ann[12]),
                                                                            float(ann[13]),
                                                                            float(ann[10]), float(ann[8]),
                                                                            float(ann[9]),
                                                                            float(ann[14])]
                            info['cam_instances']['CAM2'][-1]['bbox_label_3d'] = pcdCategories[ann[0]]
                            info['cam_instances']['CAM2'][-1]['bbox_3d_isvalid'] = True
                            info['cam_instances']['CAM2'][-1][
                                'velocity'] = 0  # If there is no need to use it, you can use None instead
                            info['cam_instances']['CAM2'][-1][
                                'center_2d'] = [float(ann[15]), float(
                                ann[16])]  # If there is no need to use it, you can use None instead
                            info['cam_instances']['CAM2'][-1][
                                'depth'] = float(ann[13])  # If there is no need to use it, you can use None instead

        # print(file_name)
        name = file_name + '.jpg'
        if name in train_dict:
            train_infos.append(info)
        else:
            val_infos.append(info)

    return train_infos, val_infos


if __name__ == '__main__':
    # Directory containing the files
    data_directory = "/SoftwareMotion/swmotion-user-data/kimia.kamiyab/datasets/Mono3d/all_cam_dataset/"  # Replace with your directory
    kitti_directory = "data/kitti"
    train_val_split = 10
    num_classes = 4
    if not os.path.exists(kitti_directory):
        os.makedirs(kitti_directory)

    clear_directory(kitti_directory)
    create_directories(kitti_directory, ['images', 'labels', 'ImageSets'])
    process_files(data_directory, num_classes)

    # Define directory and file paths
    image_sets_dir = os.path.join(kitti_directory, 'ImageSets')
    train_txt_file = os.path.join(image_sets_dir, 'train.txt')
    val_txt_file = os.path.join(image_sets_dir, 'val.txt')

    images = [f for f in os.listdir(os.path.join(kitti_directory, 'images'))]
    # Open the text files in append mode ('a') to add new entries
            # Assuming you're using the file name directly   
            # Decide the condition to separate train and validation (for example, 80-20 split)
            # Example: You could decide based on the index or randomly assign them
            # if some_condition_for_train(file):
            #     train_file.write(f"{image_name}\n")
            # else:
            #     val_file.write(f"{image_name}\n")
    create_custom_dataset_infos(kitti_directory, train_val_split, num_classes) # 10% of the dataset will be for evaluation

    # info_file = load(r"D:\work\Software-motion\fcos3d\main-version\mmdetection3d\data\kitti\kitti_infos_train.pkl")
    # print(info_file)
