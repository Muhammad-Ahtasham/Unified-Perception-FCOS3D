import os
from mmengine import load
import numpy as np
import cv2
import mmcv
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.visualization import Det3DLocalVisualizer
from mmdet3d.structures import CameraInstance3DBoxes
import shutil


class RandomRotation(BaseTransform):
    def __init__(self):
        """
        Randomly rotate the image, 3D bounding boxes, image or point cloud
        around the Z-axis (yaw) by 0°, 90°, 180°, or 270°.
        """
        # Allowed angles in degrees
        self.angle_choices_deg = [0, 90, 180, 270]

    def transform(self, results):
        """
        Apply fixed-angle random rotation to the image, 3D bounding boxes, and point cloud.

        Args:
            results (dict): Dictionary containing 'img', 'gt_bboxes_3d', 'centers_2d', and other metadata.

        Returns:
            dict: Transformed results with rotated image, 3D bounding boxes, and point cloud.
        """
        # Choose a random angle from the set
        angle_deg = np.random.choice(self.angle_choices_deg)
        angle_rad = np.radians(angle_deg)

        # Get image and its dimensions
        img = results['img']
        h, w = img.shape[:2]
        center = (w / 2, h / 2)

        # Rotate the image
        rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, scale=1.0)
        rotated_img = cv2.warpAffine(img, rotation_matrix, (w, h), flags=cv2.INTER_LINEAR)
        results['img'] = rotated_img
        # Adjust camera intrinsics (cam2img)
        cam2img = results['cam2img'].copy()
        rot_matrix_3x3 = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad),  np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        if angle_deg == 270 or angle_deg == 90:
            rot_matrix_3x3 = np.array([
                [-np.cos(angle_rad), np.sin(angle_rad), 0],
                [-np.sin(angle_rad), -np.cos(angle_rad), 0],
                [0, 0, 1]])
        cam2img[:3, :3] = cam2img[:3, :3] @ rot_matrix_3x3
        results['cam2img'] = cam2img
        # Rotate 2D centers
        if 'centers_2d' in results:
            centers_2d = results['centers_2d']
            if len(centers_2d) > 0:
                centers_2d_hom = np.hstack([centers_2d, np.ones((len(centers_2d), 1))])
                rotated_centers_2d_hom = np.dot(centers_2d_hom, rotation_matrix.T)
                results['centers_2d'] = rotated_centers_2d_hom[:, :2]

        # Rotate 2D bounding boxes
        if 'gt_bboxes' in results:
            new_bboxes = []
            for i in range(len(results['gt_bboxes'])):
                x_min, y_min, x_max, y_max = results['gt_bboxes'][i]
                corners = np.array([
                    [x_min, y_min],
                    [x_max, y_min],
                    [x_max, y_max],
                    [x_min, y_max]
                ], dtype=np.float32)
                corners_hom = np.hstack([corners, np.ones((4, 1))])
                rotated_corners = np.dot(corners_hom, rotation_matrix.T)
                x_coords = rotated_corners[:, 0]
                y_coords = rotated_corners[:, 1]
                new_bboxes.append((
                    x_coords.min(), y_coords.min(),
                    x_coords.max(), y_coords.max()
                ))
            results['gt_bboxes'] = np.array(new_bboxes)

        results['rot_angle'] = angle_rad
        return results

def process_pkls(input_path, output_folder):
    info_file = load(input_path)

    for i in range(len(info_file['data_list'])):
        cam2img = np.array(info_file['data_list'][i]['images']['CAM2']['cam2img'], dtype=np.float32)
        bboxes_3d = []
        centers_2d = []
        bboxes_2d = []
        img_path = info_file['data_list'][i]['images']['CAM2']['img_path']
        img = mmcv.imread(info_file['data_list'][i]['images']['CAM2']['img_path'])
        for instance in info_file['data_list'][i]['instances']:
            bboxes_3d.append(instance['bbox_3d'])
            centers_2d.append(instance['center_2d'])
            bboxes_2d.append(instance['bbox'])
        gt_bboxes_3d = np.array(bboxes_3d, dtype=np.float32) #[x, y, z, w, h, l, yaw]
        gt_centers_2d = np.array(centers_2d, dtype=np.float32)
        gt_bboxes_2d = np.array(bboxes_2d, dtype=np.float32)
        results = {
            'img': img,
            'cam2img': cam2img,
            'gt_bboxes': gt_bboxes_2d,
            'centers_2d': gt_centers_2d
        }

        transformer = RandomRotation()
        transformed = transformer.transform(results)

        gt_bboxes_3d = CameraInstance3DBoxes(gt_bboxes_3d, origin=(0.5, 0.5, 0))
        input_meta = {'cam2img': transformed['cam2img']}
        visualizer = Det3DLocalVisualizer()
        output_path_3d = output_folder +'/3d/'+ img_path.split('/')[-1]
        output_path_2d = output_folder + '/2d/' + img_path.split('/')[-1]
        visualizer.set_image(transformed['img'])
        # project 3D bboxes to image
        visualizer.draw_proj_bboxes_3d(gt_bboxes_3d, input_meta)
        # visualizer.show()
        img_result = visualizer.get_image()
        # Save the visualization result
        os.makedirs(os.path.dirname(output_path_3d), exist_ok=True)
        mmcv.imwrite(img_result, output_path_3d)
        print(f"Saved visualization to {output_path_3d}\n with {np.degrees(transformed['rot_angle'])} degree")

        img = mmcv.imshow_bboxes(
            transformed['img'], transformed['gt_bboxes'],
            colors='red', thickness=2, show=False
        )
        # Save the visualization result
        mmcv.imwrite(img, output_path_2d)
        print(f"Saved visualization to {output_path_2d}")



# Example Usage
input_folder = "D:/work/Software-motion/fcos3d/main-version/mmdetection3d/data/kitti/kitti_infos_val.pkl"
output_folder = "D:/work/Software-motion/fcos3d/main-version/mmdetection3d/data/transform-output/"

if os.path.exists(output_folder) and os.path.isdir(output_folder):
        for item in os.listdir(output_folder):
            item_path = os.path.join(output_folder, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
        print(f"Emptied folder: {output_folder}")
os.makedirs(os.path.dirname(output_folder +'/3d/'), exist_ok=True)
os.makedirs(os.path.dirname(output_folder +'/2d/'), exist_ok=True)
process_pkls(input_folder, output_folder)