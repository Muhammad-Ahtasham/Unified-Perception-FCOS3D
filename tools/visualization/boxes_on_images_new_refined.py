import json
import cv2
import numpy as np
import os
import re

def load_annotations(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data["annos"]


# Generate rotation matrix from Euler angles (ZYX order)
def get_rotation_matrix(angles):
    roll, pitch, yaw = angles
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(roll), -np.sin(roll)],
                   [0, np.sin(roll), np.cos(roll)]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                   [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                   [np.sin(yaw), np.cos(yaw), 0],
                   [0, 0, 1]])
    return Rx @ Ry @ Rz


# Project 3D points to the 2D image plane
def project_to_image_plane(points_3d, intrinsic, extrinsic):
    points_homogeneous = np.hstack((points_3d, np.ones((points_3d.shape[0], 1))))
    points_camera = (extrinsic @ points_homogeneous.T).T
    points_camera = points_camera[points_camera[:, 2] > 0]  # Keep points in front of the camera
    if points_camera.shape[0] == 0:
        return np.array([])  # No valid points
    points_image = (intrinsic @ points_camera[:, :3].T).T
    points_image[:, 0] /= points_image[:, 2]
    points_image[:, 1] /= points_image[:, 2]
    return points_image[:, :2]


# Draw bounding boxes on image
def draw_bounding_boxes(image, annotations, intrinsic, extrinsic, distortion_coeffs):
    h, w = image.shape[:2]
    new_intrinsic, _ = cv2.getOptimalNewCameraMatrix(intrinsic, distortion_coeffs, (w, h), alpha=0)
    undistorted_image = cv2.undistort(image, intrinsic, distortion_coeffs, None, new_intrinsic)

    for anno in annotations:
        center = np.array(anno["coordinate"])
        size = np.array(anno["size"])
        dx, dy, dz = size
        size[0] = dy
        size[1] = dx

        rotation = get_rotation_matrix(anno["rotation"])

        # Compute the 8 corners of the 3D bounding box
        corners = []
        for dx, dy, dz in [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                           [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]]:
            offset = np.array([dx * size[0] / 2, dy * size[1] / 2, dz * size[2] / 2])
            corner = center + rotation @ offset
            corners.append(corner)
        corners = np.array(corners)

        # Project the corners to the image plane
        corners_2d = project_to_image_plane(corners, new_intrinsic, extrinsic)
        if len(corners_2d) < 8:
            continue

        # Draw edges of the bounding box
        color = (0, 255, 0)  # Green color
        edges = [(0, 1), (1, 3), (3, 2), (2, 0),
                 (4, 5), (5, 7), (7, 6), (6, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
        for start, end in edges:
            pt1 = tuple(corners_2d[start].astype(int))
            pt2 = tuple(corners_2d[end].astype(int))
            cv2.line(undistorted_image, pt1, pt2, color, 2)
    return undistorted_image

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
                           [0, 0, 0, 1]]),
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

# Camera to Lidar Mapping
camera_to_lidar_mapping = {
    'Camera_8': 'innovusion_lidar_front',
    'Camera_9': 'innovusion_lidar_front4',
    'Camera_10': 'innovusion_lidar_front2',
    'Camera_11': 'innovusion_lidar_front3'
}


# Load annotations from JSON
def load_annotations(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data["annos"]


# Check if the corresponding 3D and 2D JSON file exists for any camera
def check_corresponding_json(image_filename, folder_path):
    pattern = r'(bag_\d+\.no_\d+)\.(Camera_\d+)\.(\d+)\.(\d+)\.jpg'
    match = re.match(pattern, image_filename)

    if match:
        bag_id = match.group(1)
        camera_name = match.group(2)
        timestamp = match.group(3)
        lidar_name = camera_to_lidar_mapping.get(camera_name)

        if lidar_name:
            # Look for corresponding 3D JSON file
            json_filename_base_3d = f"{bag_id}.{lidar_name}.{timestamp}"
            json_filename_2d = image_filename.replace('.jpg', '.json')


            # Search for corresponding files in folder
            json_3d_file = None
            json_2d_file = None

            for file in os.listdir(folder_path):
                if file.startswith(json_filename_base_3d) and file.endswith('.json'):
                    json_3d_file = file
                if file == json_filename_2d:
                    json_2d_file = file

            return json_3d_file, json_2d_file

    return None, None


# Process and save the result with matched annotations
def process_and_save(image_path, json_3d_path, json_2d_path, output_path, camera_type):
    image = cv2.imread(image_path)

    # Load 2D and 3D annotations
    annotations_3d = load_annotations(json_3d_path)
    annotations_2d = load_annotations(json_2d_path)

    # Map 2D TrackID to 3D TrackID for matching
    track_id_2d = {anno["TrackID"]: anno for anno in annotations_2d}

    # Filter 3D annotations to only include those that match TrackID in 2D
    matched_annotations = []
    for anno_3d in annotations_3d:
        track_id = anno_3d["TrackID"]
        if track_id in track_id_2d:
            matched_annotations.append(anno_3d)

    # Proceed with bounding box drawing for matching annotations
    intrinsic_matrix = intrinsics[camera_type]
    extrinsic_matrix = extrinsics[camera_type]
    distortion_coeffs = distortion_coefficients[camera_type]

    image_with_bboxes = draw_bounding_boxes(image, matched_annotations, intrinsic_matrix, extrinsic_matrix,
                                            distortion_coeffs)
    cv2.imwrite(output_path, image_with_bboxes)


# Process folder to find images and corresponding JSON files, draw bboxes, and save results
def process_folder(input_folder, output_folder):
    for filename in os.listdir(input_folder):
        if filename.endswith('.jpg'):  # Only process image files
            json_3d_filename, json_2d_filename = check_corresponding_json(filename, input_folder)
            if json_3d_filename and json_2d_filename:
                # Extract camera type from filename
                camera_type = re.search(r'(Camera_\d+)', filename).group(1)

                # Construct the full paths
                image_path = os.path.join(input_folder, filename)
                json_3d_path = os.path.join(input_folder, json_3d_filename)
                json_2d_path = os.path.join(input_folder, json_2d_filename)
                output_path = os.path.join(output_folder, f"output_{filename}")

                # Process and save the result
                process_and_save(image_path, json_3d_path, json_2d_path, output_path, camera_type)
                print(f"Processed and saved {output_path}")
            else:
                print(f"No corresponding 3D or 2D JSON file found for {filename}")


# Example usage:
input_folder = "C:/Users/NM TRADERS/Desktop/Test-087-20240729-0950"  # Replace with your folder
output_folder = "C:/Users/NM TRADERS/PycharmProjects/Test/Training_fcos_200/10K_DATA_CHECKING/output_final_refined"  # Replace with your desired output folder
os.makedirs(output_folder, exist_ok=True)  # Make sure output folder exists
process_folder(input_folder, output_folder)
