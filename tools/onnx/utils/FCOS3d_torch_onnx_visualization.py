import os
import ast
import re
from tqdm import tqdm
import cv2
import numpy as np
import mmcv
import torch
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import CameraInstance3DBoxes

# INTRINSICS = {
#     'Camera_8': np.array([[1170.335979672321, 0, 957.0745338763222, 0],
#                           [0, 1168.528989041779, 543.629582572989, 0],
#                           [0, 0, 1.0, 0],
#                           [0, 0, 0, 1.0]]),
#     'Camera_9': np.array([[1189.31845001355, 0, 955.5356539029113, 0],
#                           [0, 1177.634760397943, 523.2834855190621, 0],
#                           [0, 0, 1, 0]]),
#     'Camera_10': np.array([[1028.444778264072, 0, 979.6271003014916, 0],
#                            [0, 1020.304846062392, 550.5253537353854, 0],
#                            [0, 0, 1, 0]]),
#     'Camera_11': np.array([[1126.378297306273, 0, 976.8474828832989, 0],
#                            [0, 1119.776384465647, 564.2579923417244, 0],
#                            [0, 0, 1, 0]]),
# }
INTRINSICS = {
    'CAM_FRONT': np.array([[1266.417203046554, 0, 816.2670197447984, 0],
                           [0, 1266.417203046554, 491.50706579294757, 0],
                           [0, 0, 1.0, 0],
                           [0, 0, 0, 1.0]],
                          ),
    'CAM_FRONT_RIGHT': np.array([[1260.8474446004698, 0, 807.968244525554, 0],
                                 [0, 1260.8474446004698, 495.3344268742088, 0],
                                 [0, 0, 1.0, 0],
                                 [0, 0, 0, 1.0]],
                                ),
    'CAM_FRONT_LEFT': np.array([[1272.5979470598488, 0, 826.6154927353808, 0],
                                [0, 1272.5979470598488, 479.75165386361925, 0],
                                [0, 0, 1.0, 0],
                                [0, 0, 0, 1.0]]),
    'CAM_BACK': np.array([[809.2209905677063, 0, 829.2196003259838, 0],
                          [0, 809.2209905677063, 481.77842384512485, 0],
                          [0, 0, 1.0, 0],
                          [0, 0, 0, 1.0]]),
    'CAM_BACK_RIGHT': np.array([[1259.5137405846733, 0, 807.2529053838625, 0],
                                [0, 1259.5137405846733, 501.19579884916527, 0],
                                [0, 0, 1.0, 0],
                                [0, 0, 0, 1.0]]),
    'CAM_BACK_LEFT': np.array([[1256.7414812095406, 0, 792.1125740759628, 0],
                               [0, 1256.7414812095406, 492.7757465151356, 0],
                               [0, 0, 1.0, 0],
                               [0, 0, 0, 1.0]]),
}


# --- Helper Functions (Combined and Refined) ---

def parse_detection_file(filepath):
    """
    Parses the custom detection text file format robustly.
    This function is from your first script and is well-suited for the job.
    """
    if not os.path.exists(filepath):
        print(f"Error: Input file not found at {filepath}")
        return []

    with open(filepath, 'r') as f:
        content = f.read()

    # Split by the main record delimiter, skipping the header
    image_records = content.split('=== Detections for Image:')[1:]

    parsed_data = []
    print("Parsing detection file...")

    for record in tqdm(image_records, desc="Parsing Records"):
        parts = record.split('--- Detections ---')
        if len(parts) != 2:
            tqdm.write("Warning: Found a malformed record block. Skipping.")
            continue

        header_part, detections_str = parts

        try:
            first_line = header_part.strip().split('\n')[0]
            image_path = first_line.replace(' ===', '').strip()
        except IndexError:
            tqdm.write("Warning: Found a record part with no valid header. Skipping.")
            continue

        detections_str = detections_str.strip()

        if not detections_str:
            detections_list = []
        else:
            try:
                detections_list = ast.literal_eval(detections_str)
            except (ValueError, SyntaxError) as e:
                tqdm.write(f"\nWarning: Could not parse detections for '{image_path}'. Reason: {e}. Skipping record.")
                continue

        parsed_data.append({
            'image_path': image_path,
            'detections': detections_list
        })

    return parsed_data


def extract_camera_type_from_path(image_path):
    """
    Extracts camera name (e.g., 'Camera_8') from the image path using regex.
    This is from your second script, needed for finding the correct intrinsics.
    """
    match = re.search(r'(CAM_BACK|CAM_BACK_LEFT|CAM_BACK_RIGHT|CAM_FRONT_LEFT|CAM_FRONT_RIGHT|CAM_FRONT|)',
                      image_path.split('__')[-2])
    if match:
        return match.group(1)
    return None


def visualize_2d_detections(image, detections):
    """
    Draws 2D bounding boxes and labels on an image using OpenCV.
    (Previously named visualize_detections)
    """
    label_colors = {
        "Vehicle": (0, 255, 0), "Pedestrian": (255, 100, 0),
        "Bike": (0, 0, 255), "Cyclist": (0, 255, 255)
    }

    output_image = image.copy()

    for det in detections:
        # Check if 2D bbox data is present
        if 'bbox' not in det:
            continue
        x_min, y_min, x_max, y_max = det['bbox']
        label = det['name']
        score = det.get('score', 1.0)

        top_left = (int(x_min), int(y_min))
        bottom_right = (int(x_max), int(y_max))
        color = label_colors.get(label, (255, 255, 255))

        cv2.rectangle(output_image, top_left, bottom_right, color=color, thickness=2)
        label_text = f"{label} {score:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(output_image, (top_left[0], top_left[1] - text_height - 10),
                      (top_left[0] + text_width + 4, top_left[1] - 5), color, -1)
        cv2.putText(output_image, label_text, (top_left[0] + 2, top_left[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return output_image


def visualize_3d_detections(image, detections, intrinsic_matrix):
    """
    Draws projected 3D bounding boxes on an image using mmdet3d's visualizer.
    This logic is refactored from your second script for better integration.
    """
    visualizer = Det3DLocalVisualizer()
    visualizer.set_image(image.copy())  # Use a copy to avoid drawing on the original

    all_boxes_3d = []
    for det in detections:
        # Check if all required 3D keys are present
        if not all(k in det for k in ['location', 'dimensions', 'rotation_y']):
            continue

        loc = det['location']
        dim = det['dimensions']
        rot_y = det['rotation_y']

        # Create the 7-element bbox parameter [x, y, z, w, l, h, yaw]
        # Note the dimension order swap (w,l,h -> l,w,h) typical for some toolkits
        center = np.array(loc, dtype=np.float32)
        size = np.array([dim[2], dim[0], dim[1]], dtype=np.float32)  # l, w, h -> w, l, h
        yaw = float(rot_y)
        bbox_3d = np.array([*center, *size, yaw], dtype=np.float32)
        all_boxes_3d.append(bbox_3d)

    if all_boxes_3d:
        pred_bboxes_3d = CameraInstance3DBoxes(np.array(all_boxes_3d), box_dim=7, origin=(0.35, 1.0, 0.5))

        # The mmdet3d visualizer has an assertion expecting a 3x3 K matrix.
        # We extract it from our full intrinsic matrix.
        k_matrix_for_vis = torch.from_numpy(intrinsic_matrix[:3, :3].astype(np.float32))

        visualizer.draw_proj_bboxes_3d(pred_bboxes_3d, input_meta={'cam2img': k_matrix_for_vis})

    return visualizer.get_image()


def main():
    """
    Main function to run the entire visualization pipeline.
    """

    # --- Configuration ---
    # NOTE: Your original scripts used two different input files.
    # Please ensure this path points to the single TXT file you want to process.
    # INPUT_TXT_PATH = "./tools/onnx/results/allcam/final/epoch_80_no_DCN_ONNX_structural.txt"
    # INPUT_TXT_PATH = './tools/onnx/results/nuscenes_mini/debug/epoch_80_no_DCN_ONNX_full_output_structural.txt'
    INPUT_TXT_PATH = 'tools/onnx/results/nuscenes_mini/epoch_80_no_DCN_ONNX_full_output_structural.txt'
    # Define separate output folders for 2D and 3D visualizations
    OUTPUT_FOLDER_2D = "./tools/onnx/results/onnx-vis/vis_2d"
    OUTPUT_FOLDER_3D = "./tools/onnx/results/onnx-vis/vis_3d"

    # --- Execution ---
    os.makedirs(OUTPUT_FOLDER_2D, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER_3D, exist_ok=True)
    print(f"2D output will be saved in: '{os.path.abspath(OUTPUT_FOLDER_2D)}'")
    print(f"3D output will be saved in: '{os.path.abspath(OUTPUT_FOLDER_3D)}'")

    # 1. Parse the detection file once
    all_image_data = parse_detection_file(INPUT_TXT_PATH)
    if not all_image_data:
        print("No valid data could be parsed. Exiting.")
        return

    print(f"\nSuccessfully parsed data for {len(all_image_data)} images. Starting visualization...")

    # 2. Loop through each image and generate both visualizations
    for data in tqdm(all_image_data, desc="Visualizing Images"):
        image_path = data['image_path']
        detections = data['detections']

        if not detections:
            continue

        if not os.path.exists(image_path):
            tqdm.write(f"Warning: Image file not found, skipping: {image_path}")
            continue

        # Load the base image once
        image = cv2.imread(image_path)
        if image is None:
            tqdm.write(f"Warning: Failed to load image, skipping: {image_path}")
            continue

        base_filename = os.path.basename(image_path)

        # --- Generate and Save 2D Visualization ---
        try:
            image_with_2d_boxes = visualize_2d_detections(image, detections)
            output_path_2d = os.path.join(OUTPUT_FOLDER_2D, base_filename)
            cv2.imwrite(output_path_2d, image_with_2d_boxes)
        except Exception as e:
            tqdm.write(f"Error during 2D visualization for {image_path}: {e}")

        # --- Generate and Save 3D Visualization ---
        try:
            camera_type = extract_camera_type_from_path(image_path)
            if camera_type and camera_type in INTRINSICS:
                intrinsic_matrix = INTRINSICS[camera_type]
                image_with_3d_boxes = visualize_3d_detections(image, detections, intrinsic_matrix)
                output_path_3d = os.path.join(OUTPUT_FOLDER_3D, base_filename)
                # mmcv.imwrite is a robust alternative to cv2.imwrite
                mmcv.imwrite(image_with_3d_boxes, output_path_3d)
            else:
                tqdm.write(f"Warning: No valid intrinsics found for {image_path}. Skipping 3D visualization.")
        except Exception as e:
            tqdm.write(f"Error during 3D visualization for {image_path}: {e}")

    print(f"\nProcessing complete. Visualizations saved in respective folders.")


if __name__ == "__main__":
    # To run this script, ensure you have all required libraries installed:
    # pip install opencv-python tqdm numpy torch mmcv mmdet3d
    main()