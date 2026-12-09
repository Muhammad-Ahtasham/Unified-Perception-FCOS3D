import os
import re
import json
import cv2
import numpy as np

# Camera parameters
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

# We keep the distortion coefficients dictionary for reference, but won't use it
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

camera_to_lidar_mapping = {
    'Camera_8': 'innovusion_lidar_front',
    'Camera_9': 'innovusion_lidar_front4',
    'Camera_10': 'innovusion_lidar_front2',
    'Camera_11': 'innovusion_lidar_front3'
}

def load_annotations(json_path):
    """Load annotations from a JSON file."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        return data["annos"] if "annos" in data else data
    except Exception as e:
        print(f"Error loading annotations from {json_path}: {e}")
        return []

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

# Draw bounding boxes on image - modified to remove distortion correction
def draw_bounding_boxes(image, annotations, intrinsic, extrinsic, distortion_coeffs=None):
    # No undistortion is applied - we use the original image directly
    output_image = image.copy()

    for anno in annotations:
        # Skip if required fields are missing
        if not all(k in anno for k in ["coordinate", "size", "rotation"]):
            continue
            
        center = np.array(anno["coordinate"])
        size = np.array(anno["size"])
        
        # Swap dimensions if needed based on your data format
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

        # Project the corners to the image plane - using original intrinsic matrix
        corners_2d = project_to_image_plane(corners, intrinsic, extrinsic)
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
            cv2.line(output_image, pt1, pt2, color, 2)
    
    return output_image

def find_corresponding_json(image_filename, folder_path):
    """Find the corresponding 3D JSON file for an image."""
    pattern = r'(bag_\d+\.no_\d+)\.(Camera_\d+)\.(\d+)\.(\d+)\.jpg'
    match = re.match(pattern, image_filename)
    
    if not match:
        return None
        
    bag_id = match.group(1)
    camera_name = match.group(2)
    timestamp = match.group(3)
    
    lidar_name = camera_to_lidar_mapping.get(camera_name)
    if not lidar_name:
        return None
        
    # Base name pattern for the 3D JSON file
    json_filename_base_3d = f"{bag_id}.{lidar_name}.{timestamp}"
    
    # Look for a matching JSON file in the folder
    for file in os.listdir(folder_path):
        if file.startswith(json_filename_base_3d) and file.endswith('.json'):
            return os.path.join(folder_path, file)
            
    return None

def process_image(image_path, json_3d_path, output_path, camera_type):
    """Process a single image and its corresponding 3D annotations."""
    try:
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return False
            
        # Load 3D annotations
        annotations_3d = load_annotations(json_3d_path)
        if not annotations_3d:
            print(f"No valid annotations found in {json_3d_path}")
            return False
            
        print(f"Processing {image_path} with {len(annotations_3d)} 3D annotations")
        
        # Get camera parameters
        intrinsic_matrix = intrinsics[camera_type]
        extrinsic_matrix = extrinsics[camera_type]
        
        # Draw bounding boxes without distortion correction
        image_with_bboxes = draw_bounding_boxes(image, annotations_3d, 
                                               intrinsic_matrix, extrinsic_matrix)
        
        # Save the result
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image_with_bboxes)
        print(f"Processed image saved to {output_path}")
        return True
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False

def process_folder(input_folder, output_folder, max_files=None):
    """Process all matching image and JSON files in a folder."""
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Get all jpg files in the input folder
    image_files = [f for f in os.listdir(input_folder) if f.endswith('.jpg')]
    print(f"Found {len(image_files)} image files in {input_folder}")
    
    processed_count = 0
    for image_filename in image_files:
        # Extract camera type from filename
        camera_match = re.search(r'(Camera_\d+)', image_filename)
        if not camera_match:
            print(f"Could not determine camera type for {image_filename}, skipping")
            continue
            
        camera_type = camera_match.group(1)
        image_path = os.path.join(input_folder, image_filename)
        
        # Find corresponding 3D JSON file
        json_3d_path = find_corresponding_json(image_filename, input_folder)
        if not json_3d_path:
            print(f"No corresponding 3D JSON found for {image_filename}, skipping")
            continue
        
        # Generate output path
        output_path = os.path.join(output_folder, f"{os.path.splitext(image_filename)[0]}_with_3d_boxes.jpg")
        
        # Process the image
        success = process_image(image_path, json_3d_path, output_path, camera_type)
        
        if success:
            processed_count += 1
            if max_files is not None and processed_count >= max_files:
                print(f"Reached maximum file limit ({max_files}). Stopping.")
                break
    
    print(f"Processing complete. Processed {processed_count} files.")

if __name__ == "__main__":
    # Set your input and output folders here
    input_folder = "/data8t_1/anas/SHIFT_CAM_9/CAM_9_ORIGINAL_UNCONVERTED"  # Replace with your folder path
    output_folder = "/data8t_1/anas/SHIFT_CAM_9/CAM_9_ORIGINAL_UNCONVERTED_vis_distorted"  # Replace with your output folder path
    
    # Process the folder (optional: limit the number of files to process)
    process_folder(input_folder, output_folder, max_files=50)


