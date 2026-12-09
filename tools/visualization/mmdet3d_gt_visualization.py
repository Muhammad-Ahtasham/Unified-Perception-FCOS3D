import json
import numpy as np
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import CameraInstance3DBoxes
import mmcv
import os

# Load annotations from JSON
def load_annotations(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    print("\nLoaded Annotations from JSON:")
    print(json.dumps(data, indent=4))
    return data

# Visualize bounding boxes
def visualize_bounding_boxes(data, intrinsic_matrix, img):
    visualizer = Det3DLocalVisualizer()
    input_meta = {'cam2img': intrinsic_matrix}
    img = mmcv.imconvert(img, 'bgr', 'rgb')
    visualizer.set_image(img)

    all_boxes = []
    for idx, anno in enumerate(data):
        # Parse coordinate, size, and rotation
        center = np.array(anno["coordinate"], dtype=np.float32)
        size = np.array(anno["size"], dtype=np.float32)
        yaw_angle = float(anno["rotation"][2])  # Invert yaw angle for camera

        print(f"\nAnnotation {idx + 1}: Center: {center}, Size: {size}, Yaw: {yaw_angle}")

        # Adjust size (width, length, height order)
        # size = size[[0, 1, 2]]  # Ensure proper order
        bbox_3d = np.array([*center, *size, yaw_angle], dtype=np.float32)
        all_boxes.append(bbox_3d)

    # Combine all boxes with `origin` at the bottom face
    gt_bboxes_3d = CameraInstance3DBoxes(np.array(all_boxes))
    visualizer.draw_proj_bboxes_3d(gt_bboxes_3d, input_meta)
    img_result = visualizer.get_image()

    # Save result
    output_path = "vis_results_modified/check.jpg"
    os.makedirs("vis_results_modified", exist_ok=True)
    mmcv.imwrite(img_result, output_path)
    print(f"Saved visualization to {output_path}")

# Process image and annotations
def process_image(image_path, json_path, intrinsic_matrix):
    data = load_annotations(json_path)
    img = mmcv.imread(image_path)
    visualize_bounding_boxes(data, intrinsic_matrix, img)

# Intrinsic and extrinsic matrices
intrinsic_matrix = np.array([
    [1170.335979672321, 0, 957.0745338763222],
    [0, 1168.528989041779, 543.629582572989],
    [0, 0, 1]
])

# extrinsic_matrix = np.array([
#     [-0.0241561, 0.999466, 0.0219908, -0.604871],
#     [-0.99969, -0.0240178, -0.00653237, -0.0779449],
#     [-0.00600074, -0.0221418, 0.999736, 0.283145],
#     [0, 0, 0, 1]
# ])

# File paths
image_path = "/data8T/anas/Training_Dec_2024/new data subset/bag_01.no_00003.Camera_8.1698307284.293822856.jpg"
json_path = "/data8T/anas/subset new data converted/bag_01.no_00003.innovusion_lidar_front.1698307284.272627180.json"

# Run pipeline
process_image(image_path, json_path, intrinsic_matrix)
