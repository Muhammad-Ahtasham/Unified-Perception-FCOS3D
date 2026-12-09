from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS
import mmcv
import numpy as np
import cv2
import torch
@TRANSFORMS.register_module()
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
        Apply fixed-angle random rotation to the image, cam2img, gt_bboxes, and centers_2d.

        Args:
            results (dict): Dictionary containing 'img', 'cam2img', 'gt_bboxes', and 'centers_2d'. 

        Returns:
            dict: Transformed results with rotated image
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
@TRANSFORMS.register_module()
class RandomFlip(BaseTransform):
    def __init__(self, flip_prob=0.6):
        """
        Randomly flip the image, 2D and 3D bounding boxes horizontally and/or vertically.

        Args:
            flip_prob (float): Probability of horizontal and vertical flip.
        """
        self.flip_horizontal_prob = flip_prob
        self.flip_vertical_prob = flip_prob

    def transform(self, results):
        img = results['img']
        h, w = img.shape[:2]
        do_horizontal = np.random.rand() < self.flip_horizontal_prob
        do_vertical = np.random.rand() < self.flip_vertical_prob

        # Flip image
        if do_horizontal and do_vertical:
            img = cv2.flip(img, -1)
        elif do_horizontal:
            img = cv2.flip(img, 1)
        elif do_vertical:
            img = cv2.flip(img, 0)
        results['img'] = img

        # Flip 2D centers
        if 'centers_2d' in results:
            centers = results['centers_2d']
            if do_horizontal:
                centers[:, 0] = w - centers[:, 0]
            if do_vertical:
                centers[:, 1] = h - centers[:, 1]
            results['centers_2d'] = centers

        # Flip 2D bounding boxes
        if 'gt_bboxes' in results:
            bboxes = results['gt_bboxes']
            flipped_bboxes = []
            for bbox in bboxes:
                x_min, y_min, x_max, y_max = bbox
                if do_horizontal:
                    x_min, x_max = w - x_max, w - x_min
                if do_vertical:
                    y_min, y_max = h - y_max, h - y_min
                flipped_bboxes.append([x_min, y_min, x_max, y_max])
            results['gt_bboxes'] = np.array(flipped_bboxes)

        # Flip 3D bounding boxes
        if 'gt_bboxes_3d' in results:
            bboxes_3d = results['gt_bboxes_3d']
            centers = bboxes_3d.tensor[:, :3].numpy()  # x, y, z
            sizes = bboxes_3d.tensor[:, 3:6].numpy()   # l, h, w
            yaws = bboxes_3d.tensor[:, 6].numpy()      # yaw

            if do_horizontal:
                centers[:, 0] = -centers[:, 0]
                yaws = np.pi - yaws

            if do_vertical:
                centers[:, 1] = -centers[:, 1] + sizes[:, 1]
                yaws = -yaws

            # Normalize yaw to [-π, π]
            yaws = (yaws + np.pi) % (2 * np.pi) - np.pi

            updated_tensor = np.concatenate([centers, sizes, yaws[:, None]], axis=1)
            results['gt_bboxes_3d'].tensor = torch.tensor(updated_tensor, dtype=torch.float32)
        return results

@TRANSFORMS.register_module()
class RandomCrop(BaseTransform):
    def __init__(self, crop_size_options=None):
        """
        Args:
            crop_size_options (list): List of crop size tuples (height, width).
        """
        self.crop_size_options = crop_size_options or [
            (1080, 1920), (900, 1600), (720, 1280), (450, 800), (338, 600)
        ]

    def transform(self, results):
        img = results['img']
        h, w = img.shape[:2]

        valid_sizes = [size for size in self.crop_size_options if h > size[0] and w > size[1]]
        if not valid_sizes:
            return results  # No valid crop size

        ch, cw = valid_sizes[np.random.randint(len(valid_sizes))]

        y1 = np.random.randint(0, h - ch)
        x1 = np.random.randint(0, w - cw)
        y2, x2 = y1 + ch, x1 + cw

        # Crop image
        cropped_img = img[y1:y2, x1:x2]

        if 'centers_2d' in results:
            centers = results['centers_2d'].copy()
            centers[:, 0] -= x1
            centers[:, 1] -= y1
            keep = (
                (centers[:, 0] >= 0) & (centers[:, 0] <= cw) &
                (centers[:, 1] >= 0) & (centers[:, 1] <= ch)
            )

            # If no object remains or the number of kept objects changes, skip the crop
            num_instances_before = centers.shape[0]
            num_instances_after = keep.sum()
            if num_instances_after == 0 or num_instances_after != num_instances_before:
                return results

            results['centers_2d'] = centers[keep]

            if 'gt_bboxes' in results:
                bboxes = results['gt_bboxes'][keep].copy()
                bboxes[:, [0, 2]] -= x1
                bboxes[:, [1, 3]] -= y1
                results['gt_bboxes'] = bboxes

            if 'gt_bboxes_3d' in results:
                results['gt_bboxes_3d'] = results['gt_bboxes_3d'][keep]

            if 'cam2img' in results:
                cam2img = results['cam2img'].copy()
                cam2img[0, 2] -= x1
                cam2img[1, 2] -= y1
                results['cam2img'] = cam2img

        # Only update the image if objects remain
        results['img'] = cropped_img
        results['img_shape'] = cropped_img.shape[:2]
        results['ori_shape'] = cropped_img.shape[:2]
        return results