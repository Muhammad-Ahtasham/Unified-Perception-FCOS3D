# import os
# import re
# import json
# import numpy as np
# import cv2
# import mmcv
# from mmdet3d.visualization import Det3DLocalVisualizer
# from mmdet3d.structures import CameraInstance3DBoxes

# # Intrinsics, Extrinsics, and Distortion Coefficients for all camera types
# intrinsics = {
#     'Camera_8': np.array([[1170.335979672321, 0, 957.0745338763222],
#                           [0, 1168.528989041779, 543.629582572989],
#                           [0, 0, 1]]),
#     'Camera_9': np.array([[1189.31845001355, 0, 955.5356539029113],
#                           [0, 1177.634760397943, 523.2834855190621],
#                           [0, 0, 1]]),
#     'Camera_10': np.array([[1028.444778264072, 0, 979.6271003014916],
#                            [0, 1020.304846062392, 550.5253537353854],
#                            [0, 0, 1]]),
#     'Camera_11': np.array([[1126.378297306273, 0, 976.8474828832989],
#                            [0, 1119.776384465647, 564.2579923417244],
#                            [0, 0, 1]]),
# }

# distortion_coefficients = {
#     'Camera_8': np.array([-0.3487691099377431, 0.1406639011462764,
#                           0.0004765741803053816, 0.0007804555751864781,
#                           -0.03061449907047344]),
#     'Camera_9': np.array([-0.3791275292198055, 0.17626115396029,
#                           0.004296717779367462, -0.0006988433571701329,
#                           -0.04583271567119609]),
#     'Camera_10': np.array([-0.2698564389169666, 0.08707998612780188,
#                            -0.001779827471697724, -0.002404853760440832,
#                            -0.01557565466458268]),
#     'Camera_11': np.array([-0.3451644948530723, 0.1503420779675045,
#                            -0.005387446659330776, -0.002447673901493437,
#                            -0.03671640240351118]),
# }

# # Mapping camera names to LIDAR sources
# camera_to_lidar_mapping = {
#     'Camera_8': 'innovusion_lidar_front',
#     'Camera_9': 'innovusion_lidar_front4',
#     'Camera_10': 'innovusion_lidar_front2',
#     'Camera_11': 'innovusion_lidar_front3'
# }

# def load_annotations(json_path):
#     """Load annotations from a JSON file."""
#     with open(json_path, 'r') as f:
#         data = json.load(f)
#     return data

# def check_corresponding_json(image_filename, folder_path):
#     """Check for corresponding 3D and 2D JSON files."""
#     pattern = r'(bag_\d+\.no_\d+)\.(Camera_\d+)\.(\d+)\.(\d+)\.jpg'
#     match = re.match(pattern, image_filename)

#     if match:
#         bag_id = match.group(1)
#         camera_name = match.group(2)
#         timestamp = match.group(3)
#         lidar_name = camera_to_lidar_mapping.get(camera_name)

#         if lidar_name:
#             json_filename_base_3d = f"{bag_id}.{lidar_name}.{timestamp}"

#             json_3d_file = None
#             for file in os.listdir(folder_path):
#                 if file.startswith(json_filename_base_3d) and file.endswith('.json'):
#                     json_3d_file = file

#             return json_3d_file

#     return None

# def visualize_bounding_boxes_with_distortion(annotations, intrinsic_matrix, distortion_coefficients, img_path, output_path):
#     # Load the image
#     img = mmcv.imread(img_path)
#     h, w = img.shape[:2]

#     # Adjust the intrinsic matrix with distortion correction
#     new_intrinsic, roi = cv2.getOptimalNewCameraMatrix(
#         intrinsic_matrix, distortion_coefficients, (w, h), alpha=0, newImgSize=(w, h)
#     )
#     print("Original Intrinsic Matrix:")
#     print(intrinsic_matrix)
#     print("New Intrinsic Matrix After Distortion Correction:")
#     print(new_intrinsic)

#     # Apply distortion correction to the image
#     undistorted_img = cv2.undistort(img, intrinsic_matrix, distortion_coefficients, None, new_intrinsic)

#     # Set the undistorted image for visualization
#     visualizer = Det3DLocalVisualizer()
#     visualizer.set_image(undistorted_img)

#     all_boxes = []
#     for idx, anno in enumerate(annotations):
#         center = np.array(anno["coordinate"], dtype=np.float32)
#         size = np.array([
#             float(anno["size"][0]),  # length
#             float(anno["size"][1]),  # height
#             float(anno["size"][2])   # width
#         ], dtype=np.float32)
#         yaw = -float(anno["rotation"][1])  # Use the yaw (rotation around Y-axis)

#         bbox_3d = np.array([*center, *size, yaw], dtype=np.float32)
#         all_boxes.append(bbox_3d)

#     if all_boxes:
#         gt_bboxes_3d = CameraInstance3DBoxes(np.array(all_boxes), origin=(0.5, 0.5, 0))
#         visualizer.draw_proj_bboxes_3d(gt_bboxes_3d, input_meta={'cam2img': new_intrinsic})

#     img_result = visualizer.get_image()

#     # Save the visualization result
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     mmcv.imwrite(img_result, output_path)
#     print(f"Saved visualization to {output_path}")

# def process_and_save(image_path, json_3d_path, camera_type, output_path):
#     """Process image and JSON, then save visualization."""
#     annotations_3d = load_annotations(json_3d_path)
#     intrinsic_matrix = intrinsics[camera_type]
#     distortion_coeffs = distortion_coefficients[camera_type]

#     visualize_bounding_boxes_with_distortion(annotations_3d, intrinsic_matrix, distortion_coeffs, image_path, output_path)


# def process_folder(input_folder, output_folder):
#     """Process all images in the folder and visualize bounding boxes."""
#     for filename in os.listdir(input_folder):
#         if filename.endswith('.jpg'):
#             json_3d_filename = check_corresponding_json(filename, input_folder)
#             if json_3d_filename:
#                 camera_type = re.search(r'(Camera_\d+)', filename).group(1)
#                 image_path = os.path.join(input_folder, filename)
#                 json_3d_path = os.path.join(input_folder, json_3d_filename)
#                 output_path = os.path.join(output_folder, f"output_{filename}")

#                 process_and_save(image_path, json_3d_path, camera_type, output_path)
#                 print(f"Processed and saved {output_path}")
#             else:
#                 print(f"No corresponding 3D JSON file found for {filename}")

# # Example usage
# input_folder = "/data8t_1/anas/data converted/BATCH_1_Test-095-20240806-1740"
# output_folder = "/data8t_1/anas/output/BATCH_1_Test-095-20240806-1740"
# os.makedirs(output_folder, exist_ok=True)
# process_folder(input_folder, output_folder)


import os
import re
import json
import numpy as np
import cv2
import mmcv
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import CameraInstance3DBoxes

# Intrinsics, Extrinsics, and Distortion Coefficients for all camera types
intrinsics = {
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

distortion_coefficients = {
    'Camera_8': np.array([-0.3487691099377431, 0.1406639011462764,
                          0.0004765741803053816, 0.0007804555751864781,
                          -0.03061449907047344]),
    'Camera_9': np.array([-0.3791275292198055, 0.17626115396029,
                          0.004296717779367462, -0.0006988433571701329,
                          -0.04583271567119609]),
    'Camera_10': np.array([-0.2698564389169666, 0.08707998612780188,
                           -0.001779827471697724, -0.002404853760440832,
                           -0.01557565466458268]),
    'Camera_11': np.array([-0.3451644948530723, 0.1503420779675045,
                           -0.005387446659330776, -0.002447673901493437,
                           -0.03671640240351118]),
}

# Mapping camera names to LIDAR sources
camera_to_lidar_mapping = {
    'Camera_8': 'innovusion_lidar_front',
    'Camera_9': 'innovusion_lidar_front4',
    'Camera_10': 'innovusion_lidar_front2',
    'Camera_11': 'innovusion_lidar_front3'
}

def load_annotations(json_path):
    """Load annotations from a JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def check_corresponding_json(image_filename, folder_path):
    """Check for corresponding 3D and 2D JSON files."""
    pattern = r'(bag_\d+\.no_\d+)\.(Camera_\d+)\.(\d+)\.(\d+)\.jpg'
    match = re.match(pattern, image_filename)

    if match:
        bag_id = match.group(1)
        camera_name = match.group(2)
        timestamp = match.group(3)
        lidar_name = camera_to_lidar_mapping.get(camera_name)

        if lidar_name:
            json_filename_base_3d = f"{bag_id}.{lidar_name}.{timestamp}"
            json_2d_file = image_filename.replace('.jpg', '.json')

            json_3d_file = None
            for file in os.listdir(folder_path):
                if file.startswith(json_filename_base_3d) and file.endswith('.json'):
                    json_3d_file = file

            return json_3d_file, json_2d_file

    return None, None

def visualize_bounding_boxes_with_distortion(annotations_3d, annotations_2d, intrinsic_matrix, distortion_coefficients, img_path, output_path):
    # Load the image
    img = mmcv.imread(img_path)
    h, w = img.shape[:2]

    # Adjust the intrinsic matrix with distortion correction
    new_intrinsic, roi = cv2.getOptimalNewCameraMatrix(
        intrinsic_matrix, distortion_coefficients, (w, h), alpha=0, newImgSize=(w, h)
    )
    print("Original Intrinsic Matrix:")
    print(intrinsic_matrix)
    print("New Intrinsic Matrix After Distortion Correction:")
    print(new_intrinsic)

    # Apply distortion correction to the image
    undistorted_img = cv2.undistort(img, intrinsic_matrix, distortion_coefficients, None, new_intrinsic)

    # Set the undistorted image for visualization
    visualizer = Det3DLocalVisualizer()
    visualizer.set_image(undistorted_img)

    # Create a set of TrackIDs from 2D annotations for matching
    valid_track_ids = {anno["TrackID"] for anno in annotations_2d["annos"]}

    all_boxes = []
    for idx, anno in enumerate(annotations_3d):
        if anno["TrackID"] in valid_track_ids:  # Check if TrackID exists in 2D annotations
            center = np.array(anno["coordinate"], dtype=np.float32)
            size = np.array([
                float(anno["size"][0]),  # length
                float(anno["size"][1]),  # height
                float(anno["size"][2])   # width
            ], dtype=np.float32)
            yaw = float(anno["rotation"][1])  # Use the yaw (rotation around Y-axis)

            bbox_3d = np.array([*center, *size, yaw], dtype=np.float32)
            all_boxes.append(bbox_3d)

    if all_boxes:
        gt_bboxes_3d = CameraInstance3DBoxes(np.array(all_boxes), origin=(0, 0.5, 0))
        visualizer.draw_proj_bboxes_3d(gt_bboxes_3d, input_meta={'cam2img': new_intrinsic})

    img_result = visualizer.get_image()

    # Save the visualization result
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mmcv.imwrite(img_result, output_path)
    print(f"Saved visualization to {output_path}")

def process_and_save(image_path, json_3d_path, json_2d_path, camera_type, output_path):
    """Process image and JSON, then save visualization."""
    annotations_3d = load_annotations(json_3d_path)["annos"] if "annos" in load_annotations(json_3d_path) else load_annotations(json_3d_path)
    annotations_2d = load_annotations(json_2d_path)
    intrinsic_matrix = intrinsics[camera_type]
    distortion_coeffs = distortion_coefficients[camera_type]

    visualize_bounding_boxes_with_distortion(annotations_3d, annotations_2d, intrinsic_matrix, distortion_coeffs, image_path, output_path)

def process_folder(input_folder, output_folder):
    """Process all images in the folder and visualize bounding boxes."""
    for filename in os.listdir(input_folder):
        if filename.endswith('.jpg'):
            json_3d_filename, json_2d_filename = check_corresponding_json(filename, input_folder)
            if json_3d_filename and json_2d_filename:
                camera_type = re.search(r'(Camera_\d+)', filename).group(1)
                image_path = os.path.join(input_folder, filename)
                json_3d_path = os.path.join(input_folder, json_3d_filename)
                json_2d_path = os.path.join(input_folder, json_2d_filename)
                output_path = os.path.join(output_folder, f"output_{filename}")

                process_and_save(image_path, json_3d_path, json_2d_path, camera_type, output_path)
                print(f"Processed and saved {output_path}")
            else:
                print(f"No corresponding 3D or 2D JSON file found for {filename}")

# Example usage
input_folder = "/data8t_1/anas/data converted/BATCH_1_Test-095-20240806-0950"
output_folder = "/data8t_1/anas/output/BATCH_1_Test-095-20240806-0950"
os.makedirs(output_folder, exist_ok=True)
process_folder(input_folder, output_folder)
