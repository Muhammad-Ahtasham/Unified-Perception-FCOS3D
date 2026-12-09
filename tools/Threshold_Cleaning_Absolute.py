import numpy as np
import json
import os

def load_annotations(json_path):
    """Load annotations from a JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def project_3d_to_2d(center, size, intrinsic_matrix):
    """Project 3D bounding box to 2D CORRECTED VERSION"""
    l, h, w = size / 2  # Correct half-dimensions (remove the l=l/2 line!)
    
    # Create 3D corners using PROPER half-dimensions
    corners_3d = np.array([
        [center[0]-l, center[1]-h, center[2]-w],
        [center[0]-l, center[1]-h, center[2]+w],
        [center[0]-l, center[1]+h, center[2]-w],
        [center[0]-l, center[1]+h, center[2]+w],
        [center[0]+l, center[1]-h, center[2]-w],
        [center[0]+l, center[1]-h, center[2]+w],
        [center[0]+l, center[1]+h, center[2]-w],
        [center[0]+l, center[1]+h, center[2]+w]
    ])
    
    # Rest of the projection logic remains the same
 
    corners_2d = intrinsic_matrix @ corners_3d.T
    corners_2d = corners_2d[:2, :] / corners_2d[2, :]  # Normalize by Z
    x_min, y_min = np.min(corners_2d, axis=1)
    x_max, y_max = np.max(corners_2d, axis=1)
    bbox_2d_width = x_max - x_min
    bbox_2d_height = y_max - y_min
    x_center_2d = (x_min + x_max) / 2
    y_center_2d = (y_min + y_max) / 2
    return x_center_2d, y_center_2d, bbox_2d_width, bbox_2d_height

def transform_coordinates_from_annotations(annotations, intrinsic_matrix):
    """Transform 3D coordinates to 2D centers."""
    center_2d_annotations = []
    for anno in annotations:
        center_3d = np.array([float(coord) for coord in anno["coordinate"]], dtype=np.float32)
        coordinate_homogeneous = center_3d  # Simplified from redundant append
        pixel_coords = intrinsic_matrix @ coordinate_homogeneous
        pixel_coords /= pixel_coords[2]
        center_2d = pixel_coords[:2]
        center_2d_annotations.append(center_2d)
    return center_2d_annotations

def process_annotations(input_folder, output_folder, intrinsic_matrix, ratio_threshold=0.1, keyword="innovusion_lidar_front"):
    """Process JSON files, ignoring files where any annotation exceeds the ratio threshold."""
    os.makedirs(output_folder, exist_ok=True)
    for file_name in os.listdir(input_folder):
        if file_name.endswith('.json') and keyword in file_name:
            input_path = os.path.join(input_folder, file_name)
            annotations = load_annotations(input_path)
            center_2d_annotations = transform_coordinates_from_annotations(annotations, intrinsic_matrix)
            discard_file = False

            for anno, center_2d in zip(annotations, center_2d_annotations):
                center_3d = np.array([float(coord) for coord in anno["coordinate"]], dtype=np.float32)
                size_3d = np.array([float(dim) for dim in anno["size"]], dtype=np.float32)
                # Get projected 2D bbox center and dimensions
                proj_x, proj_y, width, height = project_3d_to_2d(center_3d, size_3d, intrinsic_matrix)
                delta_x = abs(center_2d[0] - proj_x)
                delta_y = abs(center_2d[1] - proj_y)
                # Calculate ratios with epsilon to avoid division by zero
                ratio_x = delta_x / (width + 1e-6)
                ratio_y = delta_y / (height + 1e-6)
                if ratio_x > ratio_threshold or ratio_y > ratio_threshold:
                    discard_file = True
                    break

            if not discard_file:
                output_path = os.path.join(output_folder, file_name)
                with open(output_path, 'w') as f:
                    json.dump(annotations, f, indent=4)

# Example usage with ratio threshold (default is 0.1)
input_folder = "/data8t_1/anas/LATEST_DATA_NAS_CLEANED/L4_annotated_data_all/Test-095-20240806-0950"
output_folder = "/data8t_1/anas/SHIFT_TEST/Test-095-20240806-0950_0.013"
intrinsic_matrix = np.array([
    [1170.335979672321, 0, 957.0745338763222],
    [0, 1168.528989041779, 543.629582572989],
    [0, 0, 1]
])

process_annotations(input_folder, output_folder, intrinsic_matrix, ratio_threshold=0.013)
