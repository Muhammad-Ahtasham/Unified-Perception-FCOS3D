import os
import numpy as np
import json
import pandas as pd

def load_annotations(json_path):
    """Load annotations from a JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def project_3d_to_2d(center, size, intrinsic_matrix):
    """Project 3D bounding box center to 2D."""
    l, h, w = size / 2  # Half-length, height, and width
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
    corners_2d = intrinsic_matrix @ corners_3d.T
    corners_2d = corners_2d[:2, :] / corners_2d[2, :]  # Normalize by Z
    x_min, y_min = np.min(corners_2d, axis=1)
    x_max, y_max = np.max(corners_2d, axis=1)
    x_center_2d = (x_min + x_max) / 2
    y_center_2d = (y_min + y_max) / 2
    return np.array([x_center_2d, y_center_2d])

def transform_coordinates_from_annotations(annotations, intrinsic_matrix):
    """Transform 3D coordinates from each annotation."""
    center_2d_annotations = []
    for anno in annotations:
        center_3d = np.array([float(coord) for coord in anno["coordinate"]], dtype=np.float32)
        coordinate_homogeneous = np.append(center_3d, 1)[:3]
        pixel_coords = intrinsic_matrix @ coordinate_homogeneous
        pixel_coords /= pixel_coords[2]
        center_2d = pixel_coords[:2]
        center_2d_annotations.append(center_2d)
    return center_2d_annotations

def process_annotations(json_path, intrinsic_matrix):
    """Process a single JSON file."""
    annotations = load_annotations(json_path)

    # Prepare lists for results
    annotation_index = []
    projected_2d_centers = []
    annotation_2d_centers = []
    delta_x_list = []
    delta_y_list = []

    # Get center_2d from annotations
    center_2d_from_annotations = transform_coordinates_from_annotations(annotations, intrinsic_matrix)

    for idx, anno in enumerate(annotations):
        center_3d = np.array([float(coord) for coord in anno["coordinate"]], dtype=np.float32)
        size_3d = np.array([float(dim) for dim in anno["size"]], dtype=np.float32)

        center_2d_projected = project_3d_to_2d(center_3d, size_3d, intrinsic_matrix)

        delta_x = center_2d_projected[0] - center_2d_from_annotations[idx][0]
        delta_y = center_2d_projected[1] - center_2d_from_annotations[idx][1]

        # Append to lists
        annotation_index.append(idx + 1)
        projected_2d_centers.append(center_2d_projected.tolist())
        annotation_2d_centers.append(center_2d_from_annotations[idx].tolist())
        delta_x_list.append(delta_x)
        delta_y_list.append(delta_y)

    # Calculate means
    mean_projected_x = np.mean([c[0] for c in projected_2d_centers])
    mean_projected_y = np.mean([c[1] for c in projected_2d_centers])
    mean_annotations_x = np.mean([c[0] for c in annotation_2d_centers])
    mean_annotations_y = np.mean([c[1] for c in annotation_2d_centers])
    mean_delta_x = np.mean(delta_x_list)
    mean_delta_y = np.mean(delta_y_list)

    # Create a DataFrame for results
    excel_data = pd.DataFrame({
        "JSON File": [os.path.basename(json_path)] * len(annotation_index) + ["Mean"],
        "Annotation Index": annotation_index + ["Mean"],
        "Projected Center 2D": projected_2d_centers + [[mean_projected_x, mean_projected_y]],
        "Annotation Center 2D": annotation_2d_centers + [[mean_annotations_x, mean_annotations_y]],
        "Delta X": delta_x_list + [mean_delta_x],
        "Delta Y": delta_y_list + [mean_delta_y]
    })
    return excel_data

def process_json_folder(folder_path, intrinsic_matrix, output_excel_path, keyword="innovusion_lidar_front"):
    """Process all JSON files in a folder and save results in a single Excel file."""
    all_results = []  # List to store data from all JSON files

    for root, _, files in os.walk(folder_path):
        for file in files:
            if keyword in file and file.endswith('.json'):
                json_path = os.path.join(root, file)
                results = process_annotations(json_path, intrinsic_matrix)
                all_results.append(results)

    # Combine all results into a single DataFrame
    combined_results = pd.concat(all_results, ignore_index=True)

    # Save combined results to a single Excel file
    combined_results.to_excel(output_excel_path, index=False)
    print(f"All results saved to {output_excel_path}")

# Example usage:
if __name__ == "__main__":
    folder_path = "/data8t_1/anas/NEW_1/folder_for_stats"
    output_excel_path = "/data8t_1/anas/NEW_1/latest_stats_all.xlsx"
    intrinsic_matrix = np.array([[1220.4565, 0, 962.8111],
                                  [0, 1213.6850, 538.8116],
                                  [0, 0, 1]])
    process_json_folder(folder_path, intrinsic_matrix, output_excel_path)
