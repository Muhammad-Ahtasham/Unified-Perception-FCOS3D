# Copyright (c) OpenMMLab. All rights reserved.
import gc
import io as sysio
import numba
import numpy as np
from shapely.geometry import Polygon


def create_rotated_box(center, width, height, angle):
    """
    创建一个旋转矩形
    :param center: 矩形中心 (x, y)
    :param width: 矩形宽度
    :param height: 矩形高度
    :param angle: 旋转角度（弧度）
    :return: 旋转矩形的四个顶点坐标
    """
    c_x, c_y = center
    dx = width / 2
    dy = height / 2
    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)
    # 计算旋转矩形的四个顶点
    x1 = c_x + dx * cos_theta - dy * sin_theta
    y1 = c_y + dx * sin_theta + dy * cos_theta
    x2 = c_x - dx * cos_theta - dy * sin_theta
    y2 = c_y - dx * sin_theta + dy * cos_theta
    x3 = c_x - dx * cos_theta + dy * sin_theta
    y3 = c_y - dx * sin_theta - dy * cos_theta
    x4 = c_x + dx * cos_theta + dy * sin_theta
    y4 = c_y + dx * sin_theta - dy * cos_theta
    return [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]


def rotated_iou2d(box1, box2):
    """
    计算两个旋转矩形的交并比iou
    :param box1: 第一个旋转矩形，包含 (center, width, height, angle)
    :param box2: 第二个旋转矩形，包含 (center, width, height, angle)
    :return: iou
    """
    poly1 = Polygon(create_rotated_box((box1[0], box1[1]), box1[2], box1[3], box1[4]))
    poly2 = Polygon(create_rotated_box((box2[0], box2[1]), box2[2], box2[3], box2[4]))
    if not poly1.is_valid or not poly2.is_valid:
        return 0
    intersection = poly1.intersection(poly2).area
    union = poly1.area + poly2.area - intersection
    if union == 0:
        return 0
    iou = intersection / union
    return iou


def multi_rotate_iou2d(boxes1, boxes2):
    """
    计算两组旋转矩形的 IOU 值
    :param box1: 第一个旋转矩形 list = N个
    :param box2: 第二个旋转矩形 list = K个
    :return: IOU 值 list N*K个
    """
    N = boxes1.shape[0]
    K = boxes2.shape[0]
    overlaps = np.zeros((N, K), dtype=boxes1.dtype)
    for n in range(N):
        for k in range(K):
            overlaps[n, k] = rotated_iou2d(boxes1[n], boxes2[k])
    # print(overlaps)
    return overlaps


def get_bev_corners(x, y, w, l, yaw):
    # Half dimensions
    dx = w / 2
    dy = l / 2

    # Local box corners
    corners = np.array([
        [-dx, -dy],
        [dx, -dy],
        [dx, dy],
        [-dx, dy]
    ])

    # Rotation matrix
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    R = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw, cos_yaw]
    ])

    rotated_corners = (R @ corners.T).T
    translated_corners = rotated_corners + np.array([x, y])

    return translated_corners  # shape (4, 2)


def compute_height_overlap(z1, h1, z2, h2):
    # Bottom and top in Z
    z1_min, z1_max = z1 - h1 / 2, z1 + h1 / 2
    z2_min, z2_max = z2 - h2 / 2, z2 + h2 / 2

    z_overlap = max(0.0, min(z1_max, z2_max) - max(z1_min, z2_min))
    return z_overlap


def rotated_iou3d(box1, box2):
    """
    box: (x, y, z, h, w, l, yaw)
    Returns: 3D IoU between box1 and box2
    """
    # Unpack
    x1, y1, z1, h1, w1, l1, yaw1 = box1
    x2, y2, z2, h2, w2, l2, yaw2 = box2

    # Get BEV polygons
    poly1 = Polygon(get_bev_corners(x1, y1, w1, h1, yaw1))
    poly2 = Polygon(get_bev_corners(x2, y2, w2, h2, yaw2))

    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    inter_area = poly1.intersection(poly2).area
    if inter_area == 0.0:
        return 0.0

    # Height overlap
    height_overlap = compute_height_overlap(z1, h1, z2, h2)
    if height_overlap == 0.0:
        return 0.0

    # Volumes
    inter_vol = inter_area * height_overlap
    vol1 = w1 * l1 * h1
    vol2 = w2 * l2 * h2
    union_vol = vol1 + vol2 - inter_vol

    iou3d = inter_vol / union_vol if union_vol > 0 else 0.0
    return iou3d


def multi_rotate_iou3d(boxes1, boxes2):
    """
    计算两组旋转矩形的 IOU 值
    :param box1: 第一个旋转矩形 list = N个
    :param box2: 第二个旋转矩形 list = K个
    :return: IOU 值 list N*K个
    """
    N = boxes1.shape[0]
    K = boxes2.shape[0]
    overlaps = np.zeros((N, K), dtype=boxes1.dtype)
    # print(N,K)
    for n in range(N):
        for k in range(K):
            overlaps[n, k] = rotated_iou3d(boxes1[n], boxes2[k])
    # print(overlaps)
    return overlaps


@numba.jit
def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):
    scores.sort()
    scores = scores[::-1]
    current_recall = 0
    thresholds = []
    for i, score in enumerate(scores):
        l_recall = (i + 1) / num_gt
        if i < (len(scores) - 1):
            r_recall = (i + 2) / num_gt
        else:
            r_recall = l_recall
        if (((r_recall - current_recall) < (current_recall - l_recall))
                and (i < (len(scores) - 1))):
            continue
        # recall = l_recall
        thresholds.append(score)
        current_recall += 1 / (num_sample_pts - 1.0)
    return thresholds


# def clean_data(gt_anno, dt_anno, current_class, difficulty):
#     CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Vehicle-Car', 'Vehicle-Truck', 'Misc']
#     MIN_HEIGHT = [40, 25, 25]
#     MAX_OCCLUSION = [0, 1, 2]
#     MAX_TRUNCATION = [0.15, 0.3, 0.5]
#     dc_bboxes, ignored_gt, ignored_dt = [], [], []
#     current_cls_name = CLASS_NAMES[current_class].lower()
#     num_gt = len(gt_anno['name'])
#     num_dt = len(dt_anno['name'])
#     num_valid_gt = 0
#     for i in range(num_gt):
#         bbox = gt_anno['bbox'][i]
#         gt_name = gt_anno['name'][i].lower()
#         height = bbox[3] - bbox[1]
#         valid_class = -1
#         if (gt_name == current_cls_name):
#             valid_class = 1
#         elif (current_cls_name == 'Pedestrian'.lower()
#               and 'Person_sitting'.lower() == gt_name):
#             valid_class = 0
#         elif (current_cls_name == 'Car'.lower() and 'Van'.lower() == gt_name):
#             valid_class = 0
#         else:
#             valid_class = -1
#         ignore = False
#         if ((gt_anno['occluded'][i] > MAX_OCCLUSION[difficulty])
#                 or (gt_anno['truncated'][i] > MAX_TRUNCATION[difficulty])
#                 or (height <= MIN_HEIGHT[difficulty])):
#             ignore = True
#         if valid_class == 1 and not ignore:
#             ignored_gt.append(0)
#             num_valid_gt += 1
#         elif (valid_class == 0 or (ignore and (valid_class == 1))):
#             ignored_gt.append(1)
#         else:
#             ignored_gt.append(-1)
#         # for i in range(num_gt):
#         if gt_anno['name'][i] == 'DontCare':
#             dc_bboxes.append(gt_anno['bbox'][i])
#     for i in range(num_dt):
#         if (dt_anno['name'][i].lower() == current_cls_name):
#             valid_class = 1
#         else:
#             valid_class = -1
#         height = abs(dt_anno['bbox'][i, 3] - dt_anno['bbox'][i, 1])
#         if height < MIN_HEIGHT[difficulty]:
#             ignored_dt.append(1)
#         elif valid_class == 1:
#             ignored_dt.append(0)
#         else:
#             ignored_dt.append(-1)

#     return num_valid_gt, ignored_gt, ignored_dt, dc_bboxes

def categorize_data(gt_anno, dt_anno, current_class, class_list, depth_category):
    """
    Categorizes and labels the ground truth and detection annotations using depth categories (Near, Medium, Far)
    and applies medium difficulty constraints.

    Parameters:
        gt_anno (dict): Ground truth annotations with keys 'name', 'bbox', 'occluded', 'truncated', 'location'.
        dt_anno (dict): Detection annotations with keys 'name', 'bbox', 'score', 'location'.
        current_class (int): Index for the target class in CLASS_NAMES.
        depth_category (str): Depth category ('Near', 'Medium', 'Far') to filter objects based on z-coordinate.

    Returns:
        num_valid_gt (int): Number of valid (non-ignored) ground truth objects.
        ignored_gt (list): Flags for each ground truth object (0 => valid, 1 => difficult/ignored, -1 => not of current class).
        ignored_dt (list): Flags for each detection (0 => valid, 1 => difficult/ignored, -1 => not of current class).
        dc_bboxes (list): Bounding boxes labeled 'DontCare'.
    """
    # Define class names and medium difficulty constraints.
    # CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Vehicle-Car', 'Vehicle-Truck', 'Misc']
    CLASS_NAMES = class_list
    MIN_HEIGHT = 25  # Moderate difficulty
    MAX_OCCLUSION = 1  # Moderate difficulty
    MAX_TRUNCATION = 0.3  # Moderate difficulty

    # Define distance categories
    DISTANCE_CATEGORIES = {
        'Near': (0, 30),  # Z-coordinate: 0 to 30 meters (Near)
        'Medium': (30, 70),  # Z-coordinate: 30 to 70 meters (Medium)
        'Far': (70, float('inf'))  # Z-coordinate: >70 meters (Far)
    }

    dc_bboxes = []
    ignored_gt = []
    ignored_dt = []
    current_cls_name = CLASS_NAMES[current_class].lower()

    num_gt = len(gt_anno['name'])
    num_dt = len(dt_anno['name'])
    num_valid_gt = 0

    # Determine the z-range based on the given depth category
    z_min, z_max = DISTANCE_CATEGORIES[depth_category]

    # Process ground truth annotations.
    for i in range(num_gt):
        gt_name = gt_anno['name'][i].lower()
        bbox = gt_anno['bbox'][i]
        height = bbox[3] - bbox[1]
        occlusion = gt_anno['occluded'][i]
        truncation = gt_anno['truncated'][i]

        valid_class = 1 if gt_name == current_cls_name else -1
        ignore = False

        # Extract the depth (z-coordinate) of the ground truth object
        gt_z = gt_anno['location'][i][2]

        # if current_cls_name == 'vehicle':
        #     print('category,height,occlusion,truncation,gt_z:', depth_category, height, occlusion, truncation,gt_z)
        # Check if the object falls within the specified distance range and meets medium difficulty constraints
        if (not (z_min <= gt_z < z_max) or
                height < MIN_HEIGHT or
                occlusion > MAX_OCCLUSION or
                truncation > MAX_TRUNCATION):
            ignore = True

        # Update ignored ground truths based on the criteria
        if valid_class == 1 and not ignore:
            ignored_gt.append(0)  # Valid ground truth
            num_valid_gt += 1
        elif valid_class == -1:
            ignored_gt.append(-1)  # Not of the current class
        else:
            ignored_gt.append(1)  # Difficult/ignored

        # Gather "DontCare" bounding boxes.
        if gt_anno['name'][i] == 'DontCare':
            dc_bboxes.append(gt_anno['bbox'][i])

    # Process detection annotations.
    for i in range(num_dt):
        dt_name = dt_anno['name'][i].lower()
        bbox = dt_anno['bbox'][i]
        height = bbox[3] - bbox[1]

        valid_class = 1 if dt_name == current_cls_name else -1
        ignore = False

        # Extract the depth (z-coordinate) of the detection object
        dt_z = dt_anno['location'][i][2]

        # Check if the object falls within the specified distance range and meets medium difficulty constraints
        if (not (z_min <= dt_z < z_max) or height < MIN_HEIGHT):
            ignore = True

        # Update ignored detections based on the criteria
        if valid_class == 1 and not ignore:
            ignored_dt.append(0)  # Valid detection
        elif valid_class == -1:
            ignored_dt.append(-1)  # Not of the current class
        else:
            ignored_dt.append(1)  # Difficult/ignored

    return num_valid_gt, ignored_gt, ignored_dt, dc_bboxes


@numba.jit(nopython=True)
def image_box_overlap(boxes, query_boxes, criterion=-1):
    N = boxes.shape[0]
    K = query_boxes.shape[0]
    overlaps = np.zeros((N, K), dtype=boxes.dtype)
    for k in range(K):
        qbox_area = ((query_boxes[k, 2] - query_boxes[k, 0]) *
                     (query_boxes[k, 3] - query_boxes[k, 1]))
        for n in range(N):
            iw = (
                    min(boxes[n, 2], query_boxes[k, 2]) -
                    max(boxes[n, 0], query_boxes[k, 0]))
            if iw > 0:
                ih = (
                        min(boxes[n, 3], query_boxes[k, 3]) -
                        max(boxes[n, 1], query_boxes[k, 1]))
                if ih > 0:
                    if criterion == -1:
                        ua = ((boxes[n, 2] - boxes[n, 0]) *
                              (boxes[n, 3] - boxes[n, 1]) + qbox_area -
                              iw * ih)
                    elif criterion == 0:
                        ua = ((boxes[n, 2] - boxes[n, 0]) *
                              (boxes[n, 3] - boxes[n, 1]))
                    elif criterion == 1:
                        ua = qbox_area
                    else:
                        ua = 1.0
                    overlaps[n, k] = iw * ih / ua
    return overlaps


def bev_box_overlap(boxes, qboxes, criterion=-1):
    from .rotate_iou import rotate_iou_gpu_eval
    riou = rotate_iou_gpu_eval(boxes, qboxes, criterion)
    return riou


@numba.jit(nopython=True, parallel=True)
def d3_box_overlap_kernel(boxes, qboxes, rinc, criterion=-1):
    # ONLY support overlap in CAMERA, not lidar.
    # TODO: change to use prange for parallel mode, should check the difference
    N, K = boxes.shape[0], qboxes.shape[0]
    for i in numba.prange(N):
        for j in numba.prange(K):
            if rinc[i, j] > 0:
                # iw = (min(boxes[i, 1] + boxes[i, 4], qboxes[j, 1] +
                #         qboxes[j, 4]) - max(boxes[i, 1], qboxes[j, 1]))
                iw = (
                        min(boxes[i, 1], qboxes[j, 1]) -
                        max(boxes[i, 1] - boxes[i, 4],
                            qboxes[j, 1] - qboxes[j, 4]))

                if iw > 0:
                    area1 = boxes[i, 3] * boxes[i, 4] * boxes[i, 5]
                    area2 = qboxes[j, 3] * qboxes[j, 4] * qboxes[j, 5]
                    inc = iw * rinc[i, j]
                    if criterion == -1:
                        ua = (area1 + area2 - inc)
                    elif criterion == 0:
                        ua = area1
                    elif criterion == 1:
                        ua = area2
                    else:
                        ua = inc
                    rinc[i, j] = inc / ua
                else:
                    rinc[i, j] = 0.0


def d3_box_overlap(boxes, qboxes, criterion=-1):
    from .rotate_iou import rotate_iou_gpu_eval
    rinc = rotate_iou_gpu_eval(boxes[:, [0, 2, 3, 5, 6]],
                               qboxes[:, [0, 2, 3, 5, 6]], 2)
    d3_box_overlap_kernel(boxes, qboxes, rinc, criterion)
    return rinc


@numba.jit(nopython=True)
def compute_statistics_jit(overlaps,
                           gt_datas,
                           dt_datas,
                           ignored_gt,
                           ignored_det,
                           dc_bboxes,
                           metric,
                           min_overlap,
                           thresh=0,
                           compute_fp=False,
                           compute_aos=False):
    det_size = dt_datas.shape[0]
    gt_size = gt_datas.shape[0]
    dt_scores = dt_datas[:, -1]
    dt_alphas = dt_datas[:, 4]
    gt_alphas = gt_datas[:, 4]
    dt_bboxes = dt_datas[:, :4]

    assigned_detection = [False] * det_size
    ignored_threshold = [False] * det_size
    if compute_fp:
        for i in range(det_size):
            if (dt_scores[i] < thresh):
                ignored_threshold[i] = True

    NO_DETECTION = -10000000
    tp, fp, fn, similarity = 0, 0, 0, 0
    thresholds = np.zeros((gt_size,))
    thresh_idx = 0
    delta = np.zeros((gt_size,))
    delta_idx = 0

    for i in range(gt_size):
        if ignored_gt[i] == -1:
            continue
        det_idx = -1
        valid_detection = NO_DETECTION
        max_overlap = 0
        assigned_ignored_det = False

        for j in range(det_size):
            if ignored_det[j] == -1 or assigned_detection[j] or ignored_threshold[j]:
                continue
            overlap = overlaps[j, i]
            dt_score = dt_scores[j]
            if (not compute_fp and (overlap > min_overlap)
                    and dt_score > valid_detection):
                det_idx = j
                valid_detection = dt_score
            elif (compute_fp and (overlap > min_overlap)
                  and (overlap > max_overlap or assigned_ignored_det)
                  and ignored_det[j] == 0):
                max_overlap = overlap
                det_idx = j
                valid_detection = 1
                assigned_ignored_det = False
            elif (compute_fp and (overlap > min_overlap)
                  and (valid_detection == NO_DETECTION)
                  and ignored_det[j] == 1):
                det_idx = j
                valid_detection = 1
                assigned_ignored_det = True

        if (valid_detection == NO_DETECTION) and ignored_gt[i] == 0:
            fn += 1
        elif (valid_detection != NO_DETECTION and
              (ignored_gt[i] == 1 or ignored_det[det_idx] == 1)):
            assigned_detection[det_idx] = True
        elif valid_detection != NO_DETECTION:
            tp += 1
            thresholds[thresh_idx] = dt_scores[det_idx]
            thresh_idx += 1
            if compute_aos:
                delta[delta_idx] = gt_alphas[i] - dt_alphas[det_idx]
                delta_idx += 1
            assigned_detection[det_idx] = True

    if compute_fp:
        for i in range(det_size):
            if not (assigned_detection[i] or ignored_det[i] in [-1, 1] or ignored_threshold[i]):
                fp += 1
        nstuff = 0
        if metric == 0:
            overlaps_dt_dc = image_box_overlap(dt_bboxes, dc_bboxes, 0)
            for i in range(dc_bboxes.shape[0]):
                for j in range(det_size):
                    if (assigned_detection[j] or ignored_det[j] in [-1, 1] or ignored_threshold[j]):
                        continue
                    if overlaps_dt_dc[j, i] > min_overlap:
                        assigned_detection[j] = True
                        nstuff += 1
        fp -= nstuff
        if compute_aos:
            tmp = np.zeros((fp + delta_idx,))
            for i in range(delta_idx):
                tmp[i + fp] = (1.0 + np.cos(delta[i])) / 2.0
            if tp > 0 or fp > 0:
                similarity = np.sum(tmp)
            else:
                similarity = -1

    return tp, fp, fn, similarity, thresholds[:thresh_idx]


def get_split_parts(num, num_part):
    if num % num_part == 0:
        same_part = num // num_part
        return [same_part] * num_part
    else:
        same_part = num // (num_part - 1)
        remain_num = num % (num_part - 1)
        return [same_part] * (num_part - 1) + [remain_num]


@numba.jit(nopython=True)
def fused_compute_statistics(overlaps,
                             pr,
                             gt_nums,
                             dt_nums,
                             dc_nums,
                             gt_datas,
                             dt_datas,
                             dontcares,
                             ignored_gts,
                             ignored_dets,
                             metric,
                             min_overlap,
                             thresholds,
                             compute_aos=False):
    gt_num = 0
    dt_num = 0
    dc_num = 0
    for i in range(gt_nums.shape[0]):
        for t, thresh in enumerate(thresholds):
            overlap = overlaps[dt_num:dt_num + dt_nums[i],
                      gt_num:gt_num + gt_nums[i]]

            gt_data = gt_datas[gt_num:gt_num + gt_nums[i]]
            dt_data = dt_datas[dt_num:dt_num + dt_nums[i]]
            ignored_gt = ignored_gts[gt_num:gt_num + gt_nums[i]]
            ignored_det = ignored_dets[dt_num:dt_num + dt_nums[i]]
            dontcare = dontcares[dc_num:dc_num + dc_nums[i]]
            tp, fp, fn, similarity, _ = compute_statistics_jit(
                overlap,
                gt_data,
                dt_data,
                ignored_gt,
                ignored_det,
                dontcare,
                metric,
                min_overlap=min_overlap,
                thresh=thresh,
                compute_fp=True,
                compute_aos=compute_aos)
            pr[t, 0] += tp
            pr[t, 1] += fp
            pr[t, 2] += fn
            if similarity != -1:
                pr[t, 3] += similarity
        gt_num += gt_nums[i]
        dt_num += dt_nums[i]
        dc_num += dc_nums[i]


def calculate_iou_partly(dt_annos, gt_annos, metric, num_parts=50):
    """Fast iou algorithm. this function can be used independently to do result
    analysis. Must be used in CAMERA coordinate system.

    Args:
        dt_annos (dict): Must from get_label_annos() in kitti_common.py.
        gt_annos (dict): Must from get_label_annos() in kitti_common.py.
        metric (int): Eval type. 0: bbox, 1: bev, 2: 3d.
        num_parts (int): A parameter for fast calculate algorithm.
    """
    assert len(dt_annos) == len(gt_annos)
    total_gt_num = np.stack([len(a['name']) for a in gt_annos], 0)
    total_dt_num = np.stack([len(a['name']) for a in dt_annos], 0)
    num_examples = len(dt_annos)
    split_parts = get_split_parts(num_examples, num_parts)
    parted_overlaps = []
    example_idx = 0

    for num_part in split_parts:
        dt_annos_part = dt_annos[example_idx:example_idx + num_part]
        gt_annos_part = gt_annos[example_idx:example_idx + num_part]
        if metric == 0:
            dt_boxes = np.concatenate([a['bbox'] for a in dt_annos_part], 0)
            gt_boxes = np.concatenate([a['bbox'] for a in gt_annos_part], 0)
            overlap_part = image_box_overlap(dt_boxes, gt_boxes)
            # breakpoint()
        elif metric == 1:
            loc = np.concatenate(
                [a['location'][:, [0, 2]] for a in dt_annos_part], 0)
            dims = np.concatenate(
                [a['dimensions'][:, [0, 2]] for a in dt_annos_part], 0)
            rots = np.concatenate([a['rotation_y'] for a in dt_annos_part], 0)
            dt_boxes = np.concatenate([loc, dims, rots[..., np.newaxis]],
                                      axis=1)
            loc = np.concatenate(
                [a['location'][:, [0, 2]] for a in gt_annos_part], 0)
            dims = np.concatenate(
                [a['dimensions'][:, [0, 2]] for a in gt_annos_part], 0)
            rots = np.concatenate([a['rotation_y'] for a in gt_annos_part], 0)
            gt_boxes = np.concatenate([loc, dims, rots[..., np.newaxis]],
                                      axis=1)
            # overlap_part = bev_box_overlap(dt_boxes,gt_boxes).astype(np.float64)
            overlap_part = multi_rotate_iou2d(dt_boxes, gt_boxes).astype(np.float64)
            # print(overlap_part)
        elif metric == 2:
            loc = np.concatenate([a['location'] for a in dt_annos_part], 0)
            dims = np.concatenate([a['dimensions'] for a in dt_annos_part], 0)
            rots = np.concatenate([a['rotation_y'] for a in dt_annos_part], 0)
            dt_boxes = np.concatenate([loc, dims, rots[..., np.newaxis]],
                                      axis=1)
            loc = np.concatenate([a['location'] for a in gt_annos_part], 0)
            dims = np.concatenate([a['dimensions'] for a in gt_annos_part], 0)
            rots = np.concatenate([a['rotation_y'] for a in gt_annos_part], 0)
            gt_boxes = np.concatenate([loc, dims, rots[..., np.newaxis]],
                                      axis=1)
            # breakpoint()
            overlap_part = multi_rotate_iou3d(dt_boxes, gt_boxes).astype(np.float64)
            # print(overlap_part)
        else:
            raise ValueError('unknown metric')
        parted_overlaps.append(overlap_part)
        example_idx += num_part
    overlaps = []
    example_idx = 0
    for j, num_part in enumerate(split_parts):
        gt_num_idx, dt_num_idx = 0, 0
        for i in range(num_part):
            gt_box_num = total_gt_num[example_idx + i]
            dt_box_num = total_dt_num[example_idx + i]
            overlaps.append(
                parted_overlaps[j][dt_num_idx:dt_num_idx + dt_box_num,
                gt_num_idx:gt_num_idx + gt_box_num])
            gt_num_idx += gt_box_num
            dt_num_idx += dt_box_num
        example_idx += num_part

    return overlaps, parted_overlaps, total_dt_num, total_gt_num


def _prepare_data(gt_annos, dt_annos, current_class, class_list, depth_category):
    gt_datas_list = []
    dt_datas_list = []
    total_dc_num = []
    ignored_gts, ignored_dets, dontcares = [], [], []
    total_num_valid_gt = 0
    for i in range(len(gt_annos)):
        rets = categorize_data(gt_annos[i], dt_annos[i], current_class, class_list, depth_category)
        num_valid_gt, ignored_gt, ignored_det, dc_bboxes = rets
        ignored_gts.append(np.array(ignored_gt, dtype=np.int64))
        ignored_dets.append(np.array(ignored_det, dtype=np.int64))
        if len(dc_bboxes) == 0:
            dc_bboxes = np.zeros((0, 4)).astype(np.float64)
        else:
            dc_bboxes = np.stack(dc_bboxes, 0).astype(np.float64)
        total_dc_num.append(dc_bboxes.shape[0])
        dontcares.append(dc_bboxes)
        total_num_valid_gt += num_valid_gt
        gt_datas = np.concatenate(
            [gt_annos[i]['bbox'], gt_annos[i]['alpha'][..., np.newaxis]], 1)
        dt_datas = np.concatenate([
            dt_annos[i]['bbox'], dt_annos[i]['alpha'][..., np.newaxis],
            dt_annos[i]['score'][..., np.newaxis]
        ], 1)
        gt_datas_list.append(gt_datas)
        dt_datas_list.append(dt_datas)
    total_dc_num = np.stack(total_dc_num, axis=0)
    # print(current_class, depth_category, total_num_valid_gt)
    return (gt_datas_list, dt_datas_list, ignored_gts, ignored_dets, dontcares,
            total_dc_num, total_num_valid_gt)


import numpy as np
import gc


def eval_class(gt_annos,
               dt_annos,
               current_classes,
               class_list,
               depth_categories,
               metric,
               min_overlaps,
               compute_aos=False,
               num_parts=200):
    """Kitti eval. support 2d/bev/3d/aos eval. support 0.5:0.05:0.95 coco AP.

    Args:
        gt_annos (dict): Must be from get_label_annos() in kitti_common.py.
        dt_annos (dict): Must be from get_label_annos() in kitti_common.py.
        current_classes (list[int]): 0: car, 1: pedestrian, 2: cyclist.
        depth_categories (list[str]): Evaluation depth categories ('Near', 'Medium', 'Far').
        metric (int): Evaluation type. 0: bbox, 1: bev, 2: 3d.
        min_overlaps (float): Min overlap. Format: [num_overlap, metric, class].
        num_parts (int): A parameter for fast computation.

    Returns:
        dict: recall, precision, aos, total_num_valid_gt_dict, matches.
    """
    assert len(gt_annos) == len(dt_annos)
    num_examples = len(gt_annos)
    if num_examples < num_parts:
        num_parts = num_examples
    split_parts = get_split_parts(num_examples, num_parts)

    rets = calculate_iou_partly(dt_annos, gt_annos, metric, num_parts)
    overlaps, parted_overlaps, total_dt_num, total_gt_num = rets

    N_SAMPLE_PTS = 41
    num_minoverlap = len(min_overlaps)
    num_class = len(current_classes)
    num_depth_categories = len(depth_categories)
    precision = np.zeros([num_class, num_depth_categories, num_minoverlap, N_SAMPLE_PTS])
    recall = np.zeros([num_class, num_depth_categories, num_minoverlap, N_SAMPLE_PTS])
    aos = np.zeros([num_class, num_depth_categories, num_minoverlap, N_SAMPLE_PTS])

    total_num_valid_gt_dict = {}
    match_dict = {}

    for m, current_class in enumerate(current_classes):
        for idx_l, depth_category in enumerate(depth_categories):
            rets = _prepare_data(gt_annos, dt_annos, current_class, class_list, depth_category)
            (gt_datas_list, dt_datas_list, ignored_gts, ignored_dets,
             dontcares, total_dc_num, total_num_valid_gt) = rets

            total_num_valid_gt_dict[(current_class, depth_category)] = total_num_valid_gt

            for k, min_overlap in enumerate(min_overlaps[:, metric, m]):
                thresholdss = []

                for i in range(len(gt_annos)):
                    # Standard overlap for AP calculation
                    rets = compute_statistics_with_matches(
                        overlaps[i],
                        gt_datas_list[i],
                        dt_datas_list[i],
                        ignored_gts[i],
                        ignored_dets[i],
                        dontcares[i],
                        metric,
                        min_overlap=min_overlap,
                        thresh=0.0,
                        compute_fp=False,
                        return_matches=True)
                    tp, fp, fn, similarity, thresholds, _ = rets
                    thresholdss += thresholds.tolist()

                    # Separate match dict for depth error (0.1 IoU)
                    rets_depth = compute_statistics_with_matches(
                        overlaps[i],
                        gt_datas_list[i],
                        dt_datas_list[i],
                        ignored_gts[i],
                        ignored_dets[i],
                        dontcares[i],
                        metric,
                        min_overlap=0.1,
                        thresh=0.0,
                        compute_fp=False,
                        return_matches=True)
                    _, _, _, _, _, matches_depth = rets_depth

                    key = (current_class, depth_category)
                    if key not in match_dict:
                        match_dict[key] = []
                    match_dict[key].extend([(i, gt_idx, dt_idx) for gt_idx, dt_idx in matches_depth])

                thresholdss = np.array(thresholdss)
                thresholds = get_thresholds(thresholdss, total_num_valid_gt)
                thresholds = np.array(thresholds)
                pr = np.zeros([len(thresholds), 4])
                idx = 0
                for j, num_part in enumerate(split_parts):
                    gt_datas_part = np.concatenate(gt_datas_list[idx:idx + num_part], 0)
                    dt_datas_part = np.concatenate(dt_datas_list[idx:idx + num_part], 0)
                    dc_datas_part = np.concatenate(dontcares[idx:idx + num_part], 0)
                    ignored_dets_part = np.concatenate(ignored_dets[idx:idx + num_part], 0)
                    ignored_gts_part = np.concatenate(ignored_gts[idx:idx + num_part], 0)

                    fused_compute_statistics(
                        parted_overlaps[j],
                        pr,
                        total_gt_num[idx:idx + num_part],
                        total_dt_num[idx:idx + num_part],
                        total_dc_num[idx:idx + num_part],
                        gt_datas_part,
                        dt_datas_part,
                        dc_datas_part,
                        ignored_gts_part,
                        ignored_dets_part,
                        metric,
                        min_overlap=min_overlap,
                        thresholds=thresholds,
                        compute_aos=compute_aos)
                    idx += num_part
                for i in range(len(thresholds)):
                    recall[m, idx_l, k, i] = pr[i, 0] / (pr[i, 0] + pr[i, 2])
                    precision[m, idx_l, k, i] = pr[i, 0] / (pr[i, 0] + pr[i, 1])
                    if compute_aos:
                        aos[m, idx_l, k, i] = pr[i, 3] / (pr[i, 0] + pr[i, 1])
                for i in range(len(thresholds)):
                    precision[m, idx_l, k, i] = np.max(precision[m, idx_l, k, i:], axis=-1)
                    recall[m, idx_l, k, i] = np.max(recall[m, idx_l, k, i:], axis=-1)
                    if compute_aos:
                        aos[m, idx_l, k, i] = np.max(aos[m, idx_l, k, i:], axis=-1)

    ret_dict = {
        'recall': recall,
        'precision': precision,
        'orientation': aos,
        'total_num_valid_gt': total_num_valid_gt_dict,
        'matches': match_dict
    }

    del overlaps
    del parted_overlaps
    gc.collect()

    return ret_dict


def get_mAP11(prec):
    sums = 0
    for i in range(0, prec.shape[-1], 4):
        sums = sums + prec[..., i]
    return sums / 11 * 100


def get_mAP40(prec):
    sums = 0
    for i in range(1, prec.shape[-1]):
        sums = sums + prec[..., i]
    return sums / 40 * 100


def print_str(value, *arg, sstream=None):
    if sstream is None:
        sstream = sysio.StringIO()
    sstream.truncate(0)
    sstream.seek(0)
    print(value, *arg, file=sstream)
    return sstream.getvalue()


def do_eval(gt_annos,
            dt_annos,
            current_classes,
            class_list,
            min_overlaps,
            eval_types=['bbox', 'bev', '3d']):
    depth_categories = ['Near', 'Medium', 'Far']
    mAP11_bbox, mAP40_bbox, mAP11_3d, mAP40_3d, match_dict = None, None, None, None, {}

    total_num_valid_gt = {}

    if 'bbox' in eval_types:
        ret = eval_class(
            gt_annos, dt_annos, current_classes, class_list, depth_categories, 0,
            min_overlaps, compute_aos=('aos' in eval_types)
        )
        mAP11_bbox = get_mAP11(ret['precision'])
        mAP40_bbox = get_mAP40(ret['precision'])
        match_dict = ret.get('matches', {})
        total_num_valid_gt = ret.get('total_num_valid_gt', {})
        match_dict = ret.get('matches', {})
        total_num_valid_gt = ret.get('total_num_valid_gt', {})

    if '3d' in eval_types:
        ret = eval_class(
            gt_annos, dt_annos, current_classes, class_list, depth_categories, 2,
            min_overlaps
        )
        mAP11_3d = get_mAP11(ret['precision'])
        mAP40_3d = get_mAP40(ret['precision'])
        match_dict.update(ret.get('matches', {}))  # merge 3D matches too
        total_num_valid_gt.update(ret.get('total_num_valid_gt', {}))
        match_dict.update(ret.get('matches', {}))  # merge 3D matches too
        total_num_valid_gt.update(ret.get('total_num_valid_gt', {}))

    return (mAP11_bbox, mAP11_3d, mAP40_bbox, mAP40_3d, total_num_valid_gt, match_dict)


def do_coco_style_eval(gt_annos, dt_annos, current_classes, overlap_ranges,
                       compute_aos):
    # overlap_ranges: [range, metric, num_class]
    min_overlaps = np.zeros([10, *overlap_ranges.shape[1:]])
    for i in range(overlap_ranges.shape[1]):
        for j in range(overlap_ranges.shape[2]):
            min_overlaps[:, i, j] = np.linspace(*overlap_ranges[:, i, j])
    mAP_bbox, mAP_3d, mAP_bbox, mAP_3d = do_eval(gt_annos, dt_annos,
                                                 current_classes, min_overlaps,
                                                 compute_aos)
    # ret: [num_class, num_diff, num_minoverlap]
    mAP_3d = mAP_3d.mean(-1)
    return mAP_bbox, mAP_3d


def kitti_eval(gt_annos,
               dt_annos,
               current_classes,
               eval_types=['bbox', 'bev', '3d']):
    """KITTI evaluation.

    Args:
        gt_annos (list[dict]): Contain gt information of each sample.
        dt_annos (list[dict]): Contain detected information of each sample.
        current_classes (list[str]): Classes to evaluation.
        eval_types (list[str], optional): Types to eval.
            Defaults to ['bbox', 'bev', '3d'].

    Returns:
        tuple: String and dict of evaluation results.
    """
    assert len(eval_types) > 0, 'must contain at least one evaluation type'
    if 'aos' in eval_types:
        assert 'bbox' in eval_types, 'must evaluate bbox when evaluating aos'

    # class_to_name = {
    #     0: 'Pedestrian',
    #     1: 'Cyclist',
    #     2: 'Vehicle-Car',
    #     3: 'Vehicle-Truck',
    #     4: 'Misc'
    # }

    class_to_name = {}
    for i in range(len(current_classes)):
        class_to_name[i] = current_classes[i]

    print(class_to_name)
    class_list = current_classes
    ovrlps = np.ones(len(current_classes)) * 0.1
    # ovrlps[0] = 0.15
    min_overlaps = np.array([ovrlps])  # (fixed overlap, classes)
    min_overlaps = np.repeat(min_overlaps, 10, axis=0)  # (difficulties, classes)
    min_overlaps = np.expand_dims(min_overlaps, axis=0)  # Shape (1, 3, 4)
    print("________________________ min_overlaps =", min_overlaps)
    name_to_class = {v: n for n, v in class_to_name.items()}
    if not isinstance(current_classes, (list, tuple)):
        current_classes = [current_classes]
    current_classes_int = []
    for curcls in current_classes:
        if isinstance(curcls, str):
            current_classes_int.append(name_to_class[curcls])
        else:
            current_classes_int.append(curcls)
    current_classes = current_classes_int
    min_overlaps = min_overlaps[:, :, current_classes]
    result = ''
    # check whether alpha is valid
    compute_aos = False
    pred_alpha = False
    valid_alpha_gt = False
    for anno in dt_annos:
        mask = (anno['alpha'] != -10)
        if anno['alpha'][mask].shape[0] != 0:
            pred_alpha = True
            break
    for anno in gt_annos:
        if anno['alpha'][0] != -10:
            valid_alpha_gt = True
            break
    compute_aos = (pred_alpha and valid_alpha_gt)
    if compute_aos:
        eval_types.append('aos')

    mAP11_bbox, mAP11_3d, mAP40_bbox, mAP40_3d, total_num_valid_gt, match_dict = do_eval(gt_annos, dt_annos,
                                                                                         current_classes, class_list,
                                                                                         min_overlaps,
                                                                                         eval_types)
    ret_dict = {}
    depth_categories = ['Near', 'Medium', 'Far']

    # printing AP11
    result += '\n----------- AP11 Results ------------\n'
    result += '\nNear(<30m) Medium(30-70m) Far(>70m)'
    result += f"\n{'Class:':<10} {', Near'} {', Medium'} {', Far'}\n"
    for j, curcls in enumerate(current_classes):
        result += ('count of objects: ({}), ({}), ({}):\n'.format(total_num_valid_gt[(curcls, 'Near')],
                                                                  total_num_valid_gt[(curcls, 'Medium')],
                                                                  total_num_valid_gt[(curcls, 'Far')]))
        # mAP threshold array: [num_minoverlap, metric, class]
        # mAP result: [num_class, num_diff, num_minoverlap]
        curcls_name = class_to_name[curcls]
        for i in range(min_overlaps.shape[0]):
            # prepare results for print
            result += ('{} AP11@{:.2f}, {:.2f}, {:.2f}:\n'.format(
                curcls_name, *min_overlaps[i, :, j]))
            if mAP11_bbox is not None:
                result += 'bbox AP11:{:.4f}, {:.4f}, {:.4f}\n'.format(
                    *mAP11_bbox[j, :, i])
            if mAP11_3d is not None:
                result += '3d   AP11:{:.4f}, {:.4f}, {:.4f}\n'.format(
                    *mAP11_3d[j, :, i])

            # prepare results for logger
            for idx in range(3):
                if i == 0:
                    postfix = f'{depth_categories[idx]}_strict'
                else:
                    postfix = f'{depth_categories[idx]}_loose'
                prefix = f'KITTI/{curcls_name}'
                if mAP11_3d is not None:
                    ret_dict[f'{prefix}_3D_AP11_{postfix}'] = \
                        mAP11_3d[j, idx, i]
                if mAP11_bbox is not None:
                    ret_dict[f'{prefix}_2D_AP11_{postfix}'] = \
                        mAP11_bbox[j, idx, i]

    # calculate mAP11 over all classes if there are multiple classes
    if len(current_classes) > 1:
        # prepare results for print
        result += ('\nOverall AP11@{}, {}, {}:\n'.format(*depth_categories))
        if mAP11_bbox is not None:
            mAP11_bbox = mAP11_bbox.mean(axis=0)
            result += 'bbox AP11:{:.4f}, {:.4f}, {:.4f}\n'.format(
                *mAP11_bbox[:, 0])
        if mAP11_3d is not None:
            mAP11_3d = mAP11_3d.mean(axis=0)
            result += '3d   AP11:{:.4f}, {:.4f}, {:.4f}\n'.format(*mAP11_3d[:, 0])

        # prepare results for logger
        for idx in range(3):
            postfix = f'{depth_categories[idx]}'
            if mAP11_3d is not None:
                ret_dict[f'KITTI/Overall_3D_AP11_{postfix}'] = mAP11_3d[idx, 0]
            if mAP11_bbox is not None:
                ret_dict[f'KITTI/Overall_2D_AP11_{postfix}'] = \
                    mAP11_bbox[idx, 0]

    # print AP40
    result += '\n----------- AP40 Results ------------\n'
    result += f"\n{'Class:':<10} {', Near'} {', Medium'} {', Far'}\n"
    for j, curcls in enumerate(current_classes):
        curcls_name = class_to_name[curcls]
        result += ('count of objects: ({}), ({}), ({}):\n'.format(total_num_valid_gt[(curcls, 'Near')],
                                                                  total_num_valid_gt[(curcls, 'Medium')],
                                                                  total_num_valid_gt[(curcls, 'Far')]))
        # mAP threshold array: [num_minoverlap, metric, class]
        # mAP result: [num_class, num_diff, num_minoverlap]
        for i in range(min_overlaps.shape[0]):
            # prepare results for print
            result += ('{} AP40@ {:.2f}, {:.2f}, {:.2f}:\n'.format(
                curcls_name, *min_overlaps[i, :, j]))
            if mAP40_bbox is not None:
                result += 'bbox AP40: {:.4f}, {:.4f}, {:.4f}\n'.format(
                    *mAP40_bbox[j, :, i])
            if mAP40_3d is not None:
                result += '3d   AP40: {:.4f}, {:.4f}, {:.4f}\n'.format(
                    *mAP40_3d[j, :, i])

            # prepare results for logger
            for idx in range(3):
                if i == 0:
                    postfix = f'{depth_categories[idx]}_strict'
                else:
                    postfix = f'{depth_categories[idx]}_loose'
                prefix = f'KITTI/{curcls_name}'
                if mAP40_3d is not None:
                    ret_dict[f'{prefix}_3D_AP40_{postfix}'] = \
                        mAP40_3d[j, idx, i]
                if mAP40_bbox is not None:
                    ret_dict[f'{prefix}_2D_AP40_{postfix}'] = \
                        mAP40_bbox[j, idx, i]

    # calculate mAP40 over all classes if there are multiple classes
    if len(current_classes) > 1:
        # prepare results for print
        result += ('\nOverall AP40@{}, {}, {}:\n'.format(*depth_categories))
        if mAP40_bbox is not None:
            mAP40_bbox = mAP40_bbox.mean(axis=0)
            result += 'bbox AP40:{:.4f}, {:.4f}, {:.4f}\n'.format(
                *mAP40_bbox[:, 0])
        if mAP40_3d is not None:
            mAP40_3d = mAP40_3d.mean(axis=0)
            result += '3d   AP40:{:.4f}, {:.4f}, {:.4f}\n'.format(*mAP40_3d[:,
                                                                   0])

        # prepare results for logger
        for idx in range(3):
            postfix = f'{depth_categories[idx]}'
            if mAP40_3d is not None:
                ret_dict[f'KITTI/Overall_3D_AP40_{postfix}'] = mAP40_3d[idx, 0]
            if mAP40_bbox is not None:
                ret_dict[f'KITTI/Overall_2D_AP40_{postfix}'] = \
                    mAP40_bbox[idx, 0]

        # ----------------------------------- depth error -----------------------------------

        # Initialize depth_errors for each class and distance category
        # ----- Accurate Depth Error (MAE) Computation Based on AP Matches -----
        match_dict = match_dict
        depth_errors = {cls_idx: {'near': [], 'medium': [], 'far': []}
                        for cls_idx in current_classes}
        # print("Match dict keys:", match_dict.keys())
        # print("Sample matches:", list(match_dict.items())[:2])
        for (cls_idx, depth_category), matched_items in match_dict.items():
            for frame_idx, gt_idx, dt_idx in matched_items:
                gt_anno = gt_annos[frame_idx]
                dt_anno = dt_annos[frame_idx]
                # print("Frame:", frame_idx, "GT idx:", gt_idx, "DT idx:", dt_idx)
                # print("GT z:", gt_anno['location'][gt_idx][2], "DT z:", dt_anno['location'][dt_idx][2])

                # Sanity checks in case of invalid index
                if gt_idx >= len(gt_anno['location']) or dt_idx >= len(dt_anno['location']):
                    continue

                gt_z = gt_anno['location'][gt_idx][2]
                dt_z = dt_anno['location'][dt_idx][2]
                depth_error = abs(gt_z - dt_z)
                gt_z = gt_anno['location'][gt_idx][2]
                dt_z = dt_anno['location'][dt_idx][2]
                depth_error = abs(gt_z - dt_z)

                # Use GT z to assign to correct depth range
                if gt_z < 30:
                    depth_errors[cls_idx]['near'].append(depth_error)
                elif 30 <= gt_z <= 70:
                    depth_errors[cls_idx]['medium'].append(depth_error)
                else:
                    depth_errors[cls_idx]['far'].append(depth_error)

        # ---- Print Depth Error Results ----
        result += '\n------------ Depth Error (MAE) ------------\n'
        for cls_idx in current_classes:
            cls_name = class_to_name.get(cls_idx, f"Class {cls_idx}")
            result += f"\n{cls_name} {'   Near,':<10} {'Medium,':<10} {'Far'}\n"

            near = depth_errors[cls_idx]['near']
            medium = depth_errors[cls_idx]['medium']
            far = depth_errors[cls_idx]['far']

            near_mae = np.mean(near) if near else 0.0
            medium_mae = np.mean(medium) if medium else 0.0
            far_mae = np.mean(far) if far else 0.0

            near_n = len(near)
            medium_n = len(medium)
            far_n = len(far)

            result += (
                f"MAE "
                f"{near_mae:.4f}({near_n}), "
                f"{medium_mae:.4f}({medium_n}), "
                f"{far_mae:.4f}({far_n})"
            )

            ret_dict.update({
                f'KITTI/{cls_name}/Depth_Near': near_mae,
                f'KITTI/{cls_name}/Depth_Medium': medium_mae,
                f'KITTI/{cls_name}/Depth_Far': far_mae
            })

        return result, ret_dict


def kitti_eval_coco_style(gt_annos, dt_annos, current_classes):
    """coco style evaluation of kitti.

    Args:
        gt_annos (list[dict]): Contain gt information of each sample.
        dt_annos (list[dict]): Contain detected information of each sample.
        current_classes (list[str]): Classes to evaluation.

    Returns:
        string: Evaluation results.
    """
    class_to_name = {
        0: 'Car',
        1: 'Pedestrian',
        2: 'Cyclist',
        3: 'Van',
        4: 'Person_sitting',
    }
    class_to_range = {
        0: [0.5, 0.95, 10],
        1: [0.25, 0.7, 10],
        2: [0.25, 0.7, 10],
        3: [0.5, 0.95, 10],
        4: [0.25, 0.7, 10],
    }
    name_to_class = {v: n for n, v in class_to_name.items()}
    if not isinstance(current_classes, (list, tuple)):
        current_classes = [current_classes]
    current_classes_int = []
    for curcls in current_classes:
        if isinstance(curcls, str):
            current_classes_int.append(name_to_class[curcls])
        else:
            current_classes_int.append(curcls)
    current_classes = current_classes_int
    overlap_ranges = np.zeros([3, 3, len(current_classes)])
    for i, curcls in enumerate(current_classes):
        overlap_ranges[:, :, i] = np.array(class_to_range[curcls])[:,
                                  np.newaxis]
    result = ''
    # check whether alpha is valid
    compute_aos = False
    for anno in dt_annos:
        if anno['alpha'].shape[0] != 0:
            if anno['alpha'][0] != -10:
                compute_aos = True
            break
    mAPbbox, mAPbev, mAP3d, mAPaos = do_coco_style_eval(
        gt_annos, dt_annos, current_classes, overlap_ranges, compute_aos)
    for j, curcls in enumerate(current_classes):
        # mAP threshold array: [num_minoverlap, metric, class]
        # mAP result: [num_class, num_diff, num_minoverlap]
        o_range = np.array(class_to_range[curcls])[[0, 2, 1]]
        o_range[1] = (o_range[2] - o_range[0]) / (o_range[1] - 1)
        result += print_str((f'{class_to_name[curcls]} '
                             'coco AP@{:.2f}:{:.2f}:{:.2f}:'.format(*o_range)))
        result += print_str((f'bbox AP:{mAPbbox[j, 0]:.2f}, '
                             f'{mAPbbox[j, 1]:.2f}, '
                             f'{mAPbbox[j, 2]:.2f}'))
        result += print_str((f'bev  AP:{mAPbev[j, 0]:.2f}, '
                             f'{mAPbev[j, 1]:.2f}, '
                             f'{mAPbev[j, 2]:.2f}'))
        result += print_str((f'3d   AP:{mAP3d[j, 0]:.2f}, '
                             f'{mAP3d[j, 1]:.2f}, '
                             f'{mAP3d[j, 2]:.2f}'))
        if compute_aos:
            result += print_str((f'aos  AP:{mAPaos[j, 0]:.2f}, '
                                 f'{mAPaos[j, 1]:.2f}, '
                                 f'{mAPaos[j, 2]:.2f}'))
    return result


def compute_statistics_with_matches(*args, **kwargs):
    kwargs['return_matches'] = True
    return _compute_statistics_with_matches(*args, **kwargs)


def _compute_statistics_with_matches(overlaps,
                                     gt_datas,
                                     dt_datas,
                                     ignored_gt,
                                     ignored_det,
                                     dc_bboxes,
                                     metric,
                                     min_overlap,
                                     thresh=0,
                                     compute_fp=False,
                                     compute_aos=False,
                                     return_matches=False):
    # This is a copy of compute_statistics_jit logic
    # but supports returning matches (no @jit)
    det_size = dt_datas.shape[0]
    gt_size = gt_datas.shape[0]
    dt_scores = dt_datas[:, -1]
    dt_alphas = dt_datas[:, 4]
    gt_alphas = gt_datas[:, 4]
    dt_bboxes = dt_datas[:, :4]

    assigned_detection = [False] * det_size
    ignored_threshold = [False] * det_size
    if compute_fp:
        for i in range(det_size):
            if (dt_scores[i] < thresh):
                ignored_threshold[i] = True

    NO_DETECTION = -10000000
    tp, fp, fn, similarity = 0, 0, 0, 0
    thresholds = np.zeros((gt_size,))
    thresh_idx = 0
    delta = np.zeros((gt_size,))
    delta_idx = 0
    matches = []

    for i in range(gt_size):
        if ignored_gt[i] == -1:
            continue
        det_idx = -1
        valid_detection = NO_DETECTION
        max_overlap = 0
        assigned_ignored_det = False

        for j in range(det_size):
            if ignored_det[j] == -1 or assigned_detection[j] or ignored_threshold[j]:
                continue
            overlap = overlaps[j, i]
            dt_score = dt_scores[j]
            if (not compute_fp and (overlap > min_overlap)
                    and dt_score > valid_detection):
                det_idx = j
                valid_detection = dt_score
            elif (compute_fp and (overlap > min_overlap)
                  and (overlap > max_overlap or assigned_ignored_det)
                  and ignored_det[j] == 0):
                max_overlap = overlap
                det_idx = j
                valid_detection = 1
                assigned_ignored_det = False
            elif (compute_fp and (overlap > min_overlap)
                  and (valid_detection == NO_DETECTION)
                  and ignored_det[j] == 1):
                det_idx = j
                valid_detection = 1
                assigned_ignored_det = True

        if (valid_detection == NO_DETECTION) and ignored_gt[i] == 0:
            fn += 1
        elif (valid_detection != NO_DETECTION and
              (ignored_gt[i] == 1 or ignored_det[det_idx] == 1)):
            assigned_detection[det_idx] = True
        elif valid_detection != NO_DETECTION:
            tp += 1
            thresholds[thresh_idx] = dt_scores[det_idx]
            thresh_idx += 1
            matches.append((i, det_idx))
            if compute_aos:
                delta[delta_idx] = gt_alphas[i] - dt_alphas[det_idx]
                delta_idx += 1
            assigned_detection[det_idx] = True

    return tp, fp, fn, similarity, thresholds[:thresh_idx], matches
