import numpy as np
import json
import os
import glob
from pathlib import Path

def load_annotations(json_path):
    """Load annotations from a JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)

def project_3d_to_2d(center_3d, intrinsic_matrix):
    """Project a 3D point in camera coordinates to 2D pixel space using intrinsics."""
    center_homogeneous = np.array([center_3d[0], center_3d[1], center_3d[2], 1.0])
    pixel_coords = intrinsic_matrix @ center_homogeneous[:3]

    if pixel_coords[2] == 0:
        return np.array([np.inf, np.inf])  # Avoid division by zero

    pixel_coords /= pixel_coords[2]  # Normalize by depth
    return pixel_coords[:2]  # Return (x, y) in image space

def world_length_to_pixel(length_3d, depth, focal_length):
    """Convert world length (meters) to pixel length using depth and focal length."""
    if depth > 0:
        return (length_3d * focal_length) / depth  # Ensuring consistency in pixel units
    return np.inf  # If depth is invalid, return large value

def process_all_jsons(input_root, output_root, intrinsic_matrix):
    """
    Process all 3D-2D JSON pairs in the directory structure
    Args:
        input_root: Root directory containing original JSON files
        output_root: Root directory where processed JSONs will be saved
        intrinsic_matrix: Camera intrinsic matrix
    """
    # Create output root if it doesn't exist
    Path(output_root).mkdir(parents=True, exist_ok=True)
    
    # Walk through input directory
    for root, dirs, files in os.walk(input_root):
        for file in files:
            # Process only 3D lidar JSON files
            if 'innovusion_lidar_front3' in file and file.endswith('.json'):
                # Build paths
                json_3d_path = os.path.join(root, file)
                
                # Split filename to find corresponding 2D JSON
                parts = file.split('.')
                if len(parts) < 5:
                    print(f"⚠️ Invalid filename format: {file}")
                    continue
                
                # Construct 2D filename pattern: same first parts with Camera_8 and matching timestamp
                # Format: [bag].Camera_8.[timestamp1].*.json
                camera_part = parts[2].replace('innovusion_lidar_front3', 'Camera_11')
                pattern = f"{parts[0]}.{parts[1]}.{camera_part}.{parts[3]}.*.json"
                matches = glob.glob(os.path.join(root, pattern))
                
                if not matches:
                    print(f"⚠️ 2D file not found for pattern: {pattern}")
                    continue
                if len(matches) > 1:
                    print(f"⚠️ Multiple 2D matches found for {file}: {matches}")
                    continue
                
                json_2d_path = matches[0]
                
                # Create output path
                relative_path = os.path.relpath(root, input_root)
                output_dir = os.path.join(output_root, relative_path)
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                
                output_json_path = os.path.join(output_dir, file)
                
                # Process the pair
                process_single_json(json_3d_path, json_2d_path, output_json_path, intrinsic_matrix)

def process_single_json(json_3d_path, json_2d_path, output_json_path, intrinsic_matrix):
    """Process a single pair of 3D and 2D JSONs and filter based on center distance."""
    try:
        # Load annotations
        annotations_3d = load_annotations(json_3d_path)
        annotations_2d = load_annotations(json_2d_path)

        for anno in annotations_3d:
            coord = anno.get('coordinate', [])
            if len(coord) < 2:
                print(f"⚠️ Invalid coordinate in {json_3d_path}, TrackID {anno.get('TrackID', 'unknown')}: insufficient elements")
                continue
            

    

        # Extract 2D annotations
        if isinstance(annotations_2d, dict) and "annos" in annotations_2d:
            annotations_2d = annotations_2d["annos"]
        else:
            print(f"Error: Key 'annos' not found in {json_2d_path}")
            return

        # Extract 2D centers from the 2D JSON
        centers_2d_gt = {anno["TrackID"]: np.array(anno["coordinate"], dtype=np.float32) for anno in annotations_2d}

        all_within_threshold = True  # Flag to check if all bboxes pass the condition
        focal_length = intrinsic_matrix[0, 0]  # fx (assuming square pixels)

        for anno in annotations_3d:
            track_id = anno["TrackID"]
            if track_id not in centers_2d_gt:
                all_within_threshold = False
                break  # Stop checking if any TrackID is missing

            center_3d = np.array(anno["coordinate"], dtype=np.float32)
            size_3d = np.array(anno["size"], dtype=np.float32)
            length_3d = size_3d[0]  # Assuming length is the first element (meters)

            # Project 3D center to 2D pixel coordinates
            projected_center_2d = project_3d_to_2d(center_3d, intrinsic_matrix)

            # Convert length_3d to pixel space
            depth = center_3d[2]  # Z coordinate (depth in meters)
            length_3d_pixels = world_length_to_pixel(length_3d, depth, focal_length)

            # Compute distance in pixel space
            distance = np.linalg.norm(projected_center_2d - centers_2d_gt[track_id])

            # Check condition: ensuring both terms are in pixels
            if distance > length_3d_pixels:
                
                all_within_threshold = False
                break  # Stop checking if any bounding box fails

        # Save only if all bounding boxes meet the condition
        if all_within_threshold:
            
            with open(output_json_path, "w") as f:
                json.dump(annotations_3d, f, indent=4)
            print(f"✅ Saved {output_json_path}")
        else:
            print(f"❌ Rejected {os.path.basename(json_3d_path)}")

    except Exception as e:
        print(f"🔥 Error processing {json_3d_path}: {str(e)}")

if __name__ == "__main__":
    # Configuration
    INTRINSIC_MATRIX = np.array([[1126.378297306273, 0, 976.8474828832989],
                           [0, 1119.776384465647, 564.2579923417244],
                           [0, 0, 1]])
    
    INPUT_ROOT = "/data8t_1/anas/SHIFT_CAM_11/CAM_11_CLEANED/Test-118-public_road"
    OUTPUT_ROOT = "/data8t_1/anas/SHIFT_CAM_11/CAM_11_CLEANED_FINAL/Test-118-public_road"
    
    # Process all JSON pairs
    process_all_jsons(INPUT_ROOT, OUTPUT_ROOT, INTRINSIC_MATRIX)