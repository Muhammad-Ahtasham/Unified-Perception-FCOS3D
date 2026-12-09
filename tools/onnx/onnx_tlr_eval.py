import os
import torch
import numpy as np
import cv2
from mmengine import Config, load, dump, track_iter_progress
import torch.nn.functional as F
import argparse
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict

import onnxruntime
import math
from mmcv.ops import nms_rotated
class_agnostic = True
ONNX_COMPATIBLE_CONFIG_PATH = '/home/farquleet.farhat.gondal/mmdetection3d/configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py'
DEFAULT_KITTI_GT_PKL = '/data24t_1/users/farquleet.farhat.gondal/data/nuscenes_kitti_yoloc/tlr_head_val_set_subset.pkl'
DEFAULT_DATA_ROOT = ''
# ONNX_MODEL_PATH = '/home/farquleet.farhat.gondal/mmdetection3d/tools/fused_model_onnx_conversion/model_multihead_tlr_correction.onnx'
ONNX_MODEL_PATH = '/home/farquleet.farhat.gondal/mmdetection3d/tools/fused_model_onnx_conversion/multihead_fusion_tlr_fixed.onnx'
DEFAULT_ONNX_RAW_PREDS_DIR = './tools/onnx/delete_it'
DEFAULT_ONNX_OUTPUT_TXT_FILE = './tools/onnx/results/epoch_18_without_DCN_ONNX_res18.txt'
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Vehicle', 'Misc']
CLASS_NAMES = ['red', 'green', 'yellow',  'off', "unclear"]


def points_img2cam_np(points_3d: np.ndarray, proj_mat: np.ndarray) -> np.ndarray:
    points_shape = list(points_3d.shape)
    points_3d = points_3d.reshape(-1, 3)
    points_4 = np.concatenate([points_3d, np.ones((points_3d.shape[0], 1))], axis=-1)
    proj_mat_tf = proj_mat.T
    point_2d_hom = points_4 @ proj_mat_tf
    point_2d_depth = point_2d_hom[..., 2:3]
    epsilon = np.finfo(point_2d_depth.dtype).eps * 100
    point_2d_depth[np.abs(point_2d_depth) < epsilon] = epsilon
    point_2d = point_2d_hom[..., :2] / point_2d_depth
    return point_2d.reshape(points_shape[:-1] + [2])

def limit_period_np(val: np.ndarray, offset: float = 0.5, period: float = 2 * np.pi) -> np.ndarray:
    if not isinstance(period, (int, float)) or period <= 1e-8:
        raise ValueError(f"period must be positive > epsilon in limit_period_np, got {period}")
    result = val - np.floor(val / period + offset) * period
    return result

def rotation_3d_in_axis_np(points: np.ndarray, angles: np.ndarray, axis: int = 0) -> np.ndarray:
    rot_sin = np.sin(angles)
    rot_cos = np.cos(angles)
    ones = np.ones_like(rot_cos)
    zeros = np.zeros_like(rot_cos)
    if axis == 1:
        rot_mat_T = np.stack([
            rot_cos, zeros, -rot_sin,
            zeros, ones, zeros,
            rot_sin, zeros, rot_cos
        ], axis=1).reshape(-1, 3, 3)
    elif axis == 2:
        rot_mat_T = np.stack([
            rot_cos, rot_sin, zeros,
            -rot_sin, rot_cos, zeros,
            zeros, zeros, ones
        ], axis=1).reshape(-1, 3, 3)
    elif axis == 0:
        rot_mat_T = np.stack([
            ones, zeros, zeros,
            zeros, rot_cos, rot_sin,
            zeros, -rot_sin, rot_cos
        ], axis=1).reshape(-1, 3, 3)
    else:
        raise ValueError("axis should in range [0, 1, 2]")
    return np.einsum('aij,akj->aki', rot_mat_T, points)

def corners_nd_np(dims: np.ndarray, origin: float = 0.5) -> np.ndarray:
    ndim = int(dims.shape[1])
    if ndim <= 0:
        return np.empty((dims.shape[0], 0, 0), dtype=dims.dtype)
    num_corners = 2**ndim
    if num_corners > 1024:
        raise ValueError(f"Too many dimensions ({ndim}) for corner calculation.")

    unravel_indices = np.arange(num_corners)
    shape_indices = [2] * ndim
    corners_norm = np.stack(
        np.unravel_index(unravel_indices, shape_indices),
        axis=1).astype(dims.dtype)

    corners_norm = corners_norm - origin
    corners = dims.reshape(-1, 1, ndim) * corners_norm.reshape(
        1, num_corners, ndim)
    return corners

def center_to_corner_box3d_np(centers: np.ndarray,
                              dims: np.ndarray,
                              angles: Optional[np.ndarray] = None,
                              origin: float = 0.5) -> np.ndarray:
    corners = corners_nd_np(dims, origin=origin)
    if angles is not None:
        corners = rotation_3d_in_axis_np(corners, angles, axis=1)
    corners += centers.reshape(-1, 1, 3)
    return corners

def decode_location_torch(points: torch.Tensor, offsets: torch.Tensor, depths: torch.Tensor,
                          cam2img: torch.Tensor, img_scale_factor: torch.Tensor, img_shape) -> torch.Tensor:
    pred_center_2d = points - offsets
    fx = cam2img[0, 0]
    fy = cam2img[1, 1]
    cx = cam2img[0, 2]
    cy = cam2img[1, 2]

    if pred_center_2d.dim() == 1:
        pred_center_2d = pred_center_2d.unsqueeze(0)
    if depths.dim() == 1:
         depths = depths.unsqueeze(1)

    x = ((pred_center_2d[:, 0] - cx) * depths[:, 0]) / (fx + 1e-8)
    y = ((pred_center_2d[:, 1] - cy) * depths[:, 0]) / (fy + 1e-8)
    z = depths[:, 0]

    locations = torch.stack([x, y, z], dim=-1)
    return locations

def limit_period_torch(val, offset=0.0, period=2 * math.pi):
    if not isinstance(period, (int, float)) or period <= 1e-8:
        raise ValueError(f"period must be positive > epsilon, got {period}")
    return (val - offset) % period + offset

def decode_yaw_official_style(bbox: torch.Tensor, centers2d: torch.Tensor, dir_cls: torch.Tensor,
                              dir_offset: float, cam2img: torch.Tensor) -> torch.Tensor:
    if bbox.shape[0] == 0:
        return bbox
    rotsin = bbox[..., 6:7]
    rot_local_asin = torch.asin(torch.clamp(rotsin, -1+1e-6, 1-1e-6))
    dir_rot_from_asin = limit_period_torch(rot_local_asin - dir_offset, offset=0.0, period=math.pi)
    dir_rot = dir_rot_from_asin.squeeze(-1)
    local_yaw = dir_rot + dir_offset + math.pi * dir_cls.to(bbox.dtype)
    if cam2img.shape[0] < 3 or cam2img.shape[1] < 3:
        raise ValueError(f"cam2img must be at least 3x3, got {cam2img.shape}")
    fx = cam2img[0, 0]
    cx = cam2img[0, 2]
    if centers2d.shape[1] < 1:
        raise ValueError(f"centers2d must have at least 1 column (x), got {centers2d.shape}")
    ray_angle = torch.atan2(centers2d[:, 0] - cx, fx)
    global_yaw = ray_angle + local_yaw
    output_bbox = bbox.clone()
    output_bbox[:, 6] = global_yaw
    return output_bbox

def get_points_np(featmap_sizes: List[Tuple[int, int]], strides: List[int], dtype=np.float32) -> List[np.ndarray]:
    mlvl_points = []
    for i, (feat_h, feat_w) in enumerate(featmap_sizes):
        if i >= len(strides):
            raise IndexError(f"Index {i} out of bounds for strides list (length {len(strides)})")
        stride = strides[i]
        if not isinstance(stride, (int, float)) or stride <= 0:
            raise ValueError(f"Invalid stride value at index {i}: {stride}. Must be positive number.")
        if not isinstance(feat_h, int) or feat_h <= 0 or not isinstance(feat_w, int) or feat_w <= 0:
            points = np.empty((0, 2), dtype=dtype)
        else:
            if feat_w < 0 : raise ValueError("feat_w must be non-negative for np.arange")
            if feat_h < 0 : raise ValueError("feat_h must be non-negative for np.arange")
            xv, yv = np.meshgrid(np.arange(feat_w), np.arange(feat_h))
            points = np.stack((xv.flatten(), yv.flatten()), axis=-1).astype(dtype) * stride
            points += stride / 2.0
        mlvl_points.append(points)
    return mlvl_points

def nms_bev(boxes: torch.Tensor,
            scores: torch.Tensor,
            thresh: float,
            pre_max_size: Optional[int] = None,
            post_max_size: Optional[int] = None) -> torch.Tensor:
    if boxes.size(1) != 5:
        raise ValueError(f'Input boxes shape should be [N, 5], but got {boxes.shape}')
    order = scores.sort(0, descending=True)[1]
    if pre_max_size is not None:
        order = order[:pre_max_size]
    boxes = boxes[order].contiguous()
    scores = scores[order]
    boxes_for_nms_rotated = torch.stack(
        ((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
         boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1], boxes[:, 4]),
        dim=-1)
    keep_inds = nms_rotated(boxes_for_nms_rotated, scores, thresh)[1]
    keep = order[keep_inds]
    if post_max_size is not None:
        keep = keep[:post_max_size]
    return keep

def box3d_multiclass_nms(
    mlvl_bboxes: torch.Tensor,
    mlvl_bboxes_for_nms: torch.Tensor,
    mlvl_scores: torch.Tensor,
    score_thr: float,
    max_num: int,
    cfg: dict,
    mlvl_dir_scores: Optional[torch.Tensor] = None,
    mlvl_attr_scores: Optional[torch.Tensor] = None,
    mlvl_bboxes2d: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    num_classes = mlvl_scores.shape[1] - 1
    bboxes = []
    scores = []
    labels = []
    dir_scores = []
    nms_thr = cfg.get('nms_thr', cfg.get('iou_threshold', 0.5))
    use_rotate_nms = cfg.get('use_rotate_nms', True)
    for i in range(0, num_classes):
        cls_inds = mlvl_scores[:, i] > score_thr
        if not cls_inds.any():
            continue
        _scores = mlvl_scores[cls_inds, i]
        _bboxes_for_nms = mlvl_bboxes_for_nms[cls_inds, :]
        if use_rotate_nms:
            if _bboxes_for_nms.shape[1] != 5:
                 raise ValueError(f"Expected 5 columns for rotated NMS input, got {_bboxes_for_nms.shape[1]}")
            selected = nms_bev(_bboxes_for_nms, _scores, nms_thr, post_max_size=None)
        else:
            from mmcv.ops import nms
            if _bboxes_for_nms.shape[1] < 4:
                 raise ValueError(f"Expected at least 4 columns for standard NMS input, got {_bboxes_for_nms.shape[1]}")
            selected = nms(_bboxes_for_nms[:, :4].contiguous(), _scores.contiguous(), nms_thr)[1]
        _mlvl_bboxes = mlvl_bboxes[cls_inds, :]
        bboxes.append(_mlvl_bboxes[selected])
        scores.append(_scores[selected])
        cls_label = mlvl_bboxes.new_full((len(selected), ), i, dtype=torch.long)
        labels.append(cls_label)
        if mlvl_dir_scores is not None:
            _mlvl_dir_scores = mlvl_dir_scores[cls_inds]
            dir_scores.append(_mlvl_dir_scores[selected])
    if bboxes:
        bboxes = torch.cat(bboxes, dim=0)
        scores = torch.cat(scores, dim=0)
        labels = torch.cat(labels, dim=0)
        if mlvl_dir_scores is not None:
            dir_scores = torch.cat(dir_scores, dim=0)
        if bboxes.shape[0] > max_num:
            _, inds = scores.sort(descending=True)
            inds = inds[:max_num]
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            scores = scores[inds]
            if mlvl_dir_scores is not None:
                dir_scores = dir_scores[inds]
    else:
        bboxes = mlvl_bboxes.new_zeros((0, mlvl_bboxes.size(-1)))
        scores = mlvl_scores.new_zeros((0, ))
        labels = mlvl_scores.new_zeros((0, ), dtype=torch.long)
        if mlvl_dir_scores is not None and mlvl_dir_scores.numel() > 0:
             dir_scores = mlvl_dir_scores.new_zeros((0, ))
        elif mlvl_dir_scores is not None:
             dir_scores = mlvl_scores.new_zeros((0, ))
    return bboxes, scores, labels

def xywhr_to_xyxyr(boxes_xywhr: torch.Tensor) -> torch.Tensor:
    if boxes_xywhr.size(1) != 5:
        raise ValueError(f'Input boxes shape should be [N, 5], but got {boxes_xywhr.shape}')
    cx, cy, w, h, r = boxes_xywhr.unbind(dim=-1)
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return torch.stack([x1, y1, x2, y2, r], dim=-1)

def preprocess_fcos_for_onnx(img_path: str,
                             cam_intrinsics: np.ndarray,
                             model_cfg: Config,
                             target_height: int,
                             target_width: int
                             ) -> Optional[Dict[str, Any]]:
    if not os.path.exists(img_path):
        print(f"Error: Image not found: {img_path}")
        return None
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img_bgr = cv2.resize(img_bgr, (1600, 896), interpolation=cv2.INTER_CUBIC)
    if img_bgr is None:
        print(f"Error: Failed to load image: {img_path}")
        return None
    original_shape_hw = img_bgr.shape[:2]
    if cam_intrinsics.shape == (4, 4):
        cam2img = cam_intrinsics
    else:
        return None
    img_to_process_bgr = img_bgr
    current_img_shape_hw = original_shape_hw
    try:
        preprocessor_cfg = model_cfg.model.data_preprocessor
        mean_bgr = np.array(preprocessor_cfg.mean, dtype=np.float32)
        std_bgr = np.array(preprocessor_cfg.std, dtype=np.float32)
        pad_size_divisor = preprocessor_cfg.get('pad_size_divisor', 32)
    except AttributeError as e:
        print(f"Error: Could not find data_preprocessor settings in config: {e}")
        return None
    img_normalized_bgr = (img_to_process_bgr.astype(np.float32) - mean_bgr) / std_bgr
    img_chw = np.transpose(img_normalized_bgr, (2, 0, 1))
    h, w = img_chw.shape[-2:]
    pad_h = (pad_size_divisor - h % pad_size_divisor) % pad_size_divisor
    pad_w = (pad_size_divisor - w % pad_size_divisor) % pad_size_divisor
    if pad_h > 0 or pad_w > 0:
        img_padded_chw = np.pad(img_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
    else:
        img_padded_chw = img_chw
    final_input_tensor_np = np.expand_dims(img_padded_chw, axis=0).astype(np.float32)
    scale_y = target_height / original_shape_hw[0]
    scale_x = target_width / original_shape_hw[1]
    img_meta = {
        'img_path': img_path,
        'cam2img': cam2img.astype(np.float32),
        'ori_shape': original_shape_hw,
        'img_shape': current_img_shape_hw,
        'scale_factor': (scale_x, scale_y),
        'pad_shape': final_input_tensor_np.shape[-2:],
        'batch_input_shape': final_input_tensor_np.shape[-2:],
    }
    return {'onnx_input': final_input_tensor_np, 'img_meta': img_meta}

def postprocess_fcos3d_onnx(
    raw_onnx_outputs: Dict[str, Optional[List[Optional[np.ndarray]]]],
    img_meta: Dict,
    cfg: Config,
    device_str: str = 'cpu'
) -> Dict[str, np.ndarray]:
    empty_result = {'bboxes_3d': np.zeros((0, 7), dtype=np.float32),
                    'scores_3d': np.array([], dtype=np.float32),
                    'labels_3d': np.array([], dtype=np.int64)}
    
    torch_device = torch.device(device_str)

    raw_outputs_torch_fmt = []
    raw_outputs_torch_fmt.append([torch.from_numpy(t).to(torch_device) if t is not None else None for t in raw_onnx_outputs.get('cls_scores', []) or []])
    raw_outputs_torch_fmt.append([torch.from_numpy(t).to(torch_device) if t is not None else None for t in raw_onnx_outputs.get('bbox_preds', []) or []])
    raw_outputs_torch_fmt.append([torch.from_numpy(t).to(torch_device) if t is not None else None for t in raw_onnx_outputs.get('dir_cls_preds', []) or []])
    raw_outputs_torch_fmt.append([torch.from_numpy(t).to(torch_device) if t is not None else None for t in raw_onnx_outputs.get('attr_preds', []) or []])
    raw_outputs_torch_fmt.append([torch.from_numpy(t).to(torch_device) if t is not None else None for t in raw_onnx_outputs.get('centernesses', []) or []])
    
    cls_scores_list = raw_outputs_torch_fmt[0]
    bbox_preds_list = raw_outputs_torch_fmt[1]
    dir_cls_preds_list = raw_outputs_torch_fmt[2]
    attr_preds_list = raw_outputs_torch_fmt[3]
    centernesses_list = raw_outputs_torch_fmt[4]

    if not isinstance(cls_scores_list, (list, type(None))) or \
       not isinstance(bbox_preds_list, (list, type(None))) or \
       not isinstance(centernesses_list, (list, type(None))):
        return empty_result.copy()
    if not cls_scores_list or not bbox_preds_list or not centernesses_list:
        return empty_result.copy()
    if all(x is None for x in cls_scores_list) or \
       all(x is None for x in bbox_preds_list) or \
       all(x is None for x in centernesses_list):
        return empty_result.copy()

    try:
        head_cfg = cfg.model.bbox_head
        test_cfg = cfg.model.test_cfg
        strides = head_cfg.strides
    except AttributeError as e:
        print(f"Error accessing config attributes: {e}. Check config structure.")
        return empty_result.copy()
    if not isinstance(strides, (list, tuple)) or not all(isinstance(s, (int, float)) and s > 0 for s in strides):
         raise ValueError(f"Invalid strides found in config: {strides}")

    num_classes = head_cfg.num_classes
    pred_velo = head_cfg.get('pred_velo', False)
    default_reg_dims = (2, 1, 3, 1, 2) if pred_velo else (2, 1, 3, 1)
    group_reg_dims = head_cfg.get('group_reg_dims', default_reg_dims)
    raw_bbox_channels = sum(group_reg_dims)
    dir_offset = head_cfg.get('dir_offset', 0)
    score_thr = test_cfg.score_thr
    max_per_img = test_cfg.max_per_img
    if max_per_img <= 0: max_per_img = 1000
    nms_pre = test_cfg.get('nms_pre', 1000)
    if nms_pre < 0 and nms_pre != -1 : nms_pre = 1000

    num_levels = 0
    if cls_scores_list and isinstance(cls_scores_list, list):
        num_levels = len(cls_scores_list)
    
    if (bbox_preds_list is not None and len(bbox_preds_list) != num_levels) or \
       (centernesses_list is not None and len(centernesses_list) != num_levels):
        return empty_result.copy()
    if dir_cls_preds_list is not None and len(dir_cls_preds_list) != num_levels:
         pass 
    if len(strides) != num_levels:
         raise ValueError(f"Mismatch between number of levels in outputs ({num_levels}) and strides ({len(strides)})")

    featmap_sizes = []
    valid_levels = []
    for i in range(num_levels):
        cls_tensor = cls_scores_list[i]
        bbox_tensor = bbox_preds_list[i]
        center_tensor = centernesses_list[i]
        if cls_tensor is None or bbox_tensor is None or center_tensor is None:
            featmap_sizes.append((0,0))
            continue
        if not isinstance(cls_tensor, torch.Tensor) or cls_tensor.ndim != 3:
             featmap_sizes.append((0,0))
             continue
        fm_size = tuple(cls_tensor.size()[-2:])
        if fm_size[0] <= 0 or fm_size[1] <= 0:
             featmap_sizes.append((0,0))
             continue
        if bbox_tensor.ndim != 3 or bbox_tensor.shape[0] != raw_bbox_channels:
            featmap_sizes.append((0,0))
            continue
        featmap_sizes.append(fm_size)
        valid_levels.append(i)

    if not valid_levels:
        return empty_result.copy()

    valid_featmap_sizes = [featmap_sizes[i] for i in valid_levels]
    valid_strides = [strides[i] for i in valid_levels]

    if not valid_featmap_sizes or not valid_strides or len(valid_featmap_sizes) != len(valid_strides):
        return empty_result.copy()

    mlvl_points_np_list = get_points_np(valid_featmap_sizes, valid_strides, dtype=np.float32)
    mlvl_points_torch = [torch.from_numpy(p).to(torch_device) for p in mlvl_points_np_list]

    try:
        cam2img_torch = torch.from_numpy(img_meta['cam2img']).to(torch_device)
        sf_value = img_meta['scale_factor']
        if not isinstance(sf_value, (list, tuple)) or len(sf_value) != 2:
             raise TypeError(f"Expected scale_factor to be a sequence of length 2, but got {sf_value}")
        scale_factor_torch = torch.tensor(sf_value, dtype=torch.float32, device=torch_device)
        img_shape_for_decode = img_meta.get('pad_shape', img_meta['img_shape'])
    except KeyError as e:
        return empty_result.copy()
    except Exception as e:
        return empty_result.copy()

    mlvl_bboxes_decoded = []
    mlvl_scores_processed = []
    mlvl_centerness_processed = []
    mlvl_dir_scores_processed = [] if dir_cls_preds_list and any(x is not None for x in dir_cls_preds_list) else None
    
    for level_idx_in_valid, original_lvl_idx in enumerate(valid_levels):
        cls_score_lvl = cls_scores_list[original_lvl_idx]
        bbox_pred_lvl = bbox_preds_list[original_lvl_idx]
        centerness_lvl = centernesses_list[original_lvl_idx]
        dir_cls_pred_lvl = None
        if dir_cls_preds_list and original_lvl_idx < len(dir_cls_preds_list) and dir_cls_preds_list[original_lvl_idx] is not None:
             dir_cls_pred_lvl = dir_cls_preds_list[original_lvl_idx]
        points = mlvl_points_torch[level_idx_in_valid]
        if points.shape[0] == 0: continue
        num_points_lvl = points.shape[0]
        try:
            cls_score_raw = cls_score_lvl.permute(1, 2, 0).reshape(-1, num_classes)
            bbox_pred_raw = bbox_pred_lvl.permute(1, 2, 0).reshape(-1, raw_bbox_channels)
            centerness_raw = centerness_lvl.permute(1, 2, 0).reshape(-1)
            dir_cls_pred_permuted = None
            if dir_cls_pred_lvl is not None:
                 if dir_cls_pred_lvl.ndim == 3 and dir_cls_pred_lvl.shape[0] == 2:
                     dir_cls_pred_permuted = dir_cls_pred_lvl.permute(1, 2, 0).reshape(-1, 2)
        except Exception as e:
            continue
        if not (cls_score_raw.shape[0] == bbox_pred_raw.shape[0] == centerness_raw.shape[0] == num_points_lvl):
             continue
        if dir_cls_pred_permuted is not None and dir_cls_pred_permuted.shape[0] != num_points_lvl:
             dir_cls_pred_permuted = None
        scores = cls_score_raw.sigmoid()
        centerness = centerness_raw.sigmoid()
        combined_scores_for_filter = scores * centerness[:, None]
        if combined_scores_for_filter.numel() == 0: continue
        max_scores_per_point, _ = combined_scores_for_filter.max(dim=1)
        keep_inds_score = max_scores_per_point >= score_thr
        num_kept_score = keep_inds_score.sum().item() if isinstance(keep_inds_score, torch.Tensor) and keep_inds_score.numel() > 0 else 0
        if num_kept_score == 0: continue
        if nms_pre > 0 and num_kept_score > nms_pre:
            scores_pre_filt = max_scores_per_point[keep_inds_score]
            if scores_pre_filt.shape[0] > nms_pre:
                _, topk_pre_inds = scores_pre_filt.topk(nms_pre)
                original_indices = torch.where(keep_inds_score)[0]
                keep_inds = original_indices[topk_pre_inds]
            else:
                keep_inds = torch.where(keep_inds_score)[0]
        else:
            keep_inds = torch.where(keep_inds_score)[0]
        if keep_inds.numel() == 0: continue
        points_filt = points[keep_inds]
        bbox_pred = bbox_pred_raw[keep_inds]
        scores_filtered = scores[keep_inds]
        centerness_filtered = centerness[keep_inds]
        dir_cls_pred_filt = dir_cls_pred_permuted[keep_inds] if dir_cls_pred_permuted is not None else None
        start_channel = 0
        offsets_2d = bbox_pred[:, start_channel : start_channel + group_reg_dims[0]]
        start_channel += group_reg_dims[0]
        depths = bbox_pred[:, start_channel : start_channel + group_reg_dims[1]]
        start_channel += group_reg_dims[1]
        dims_3d = bbox_pred[:, start_channel : start_channel + group_reg_dims[2]]
        start_channel += group_reg_dims[2]
        rotsin = bbox_pred[:, start_channel : start_channel + group_reg_dims[3]]
        start_channel += group_reg_dims[3]
        velo_3d = None
        if pred_velo and len(group_reg_dims) > 4:
             velo_channels = group_reg_dims[4]
             if bbox_pred.shape[1] >= start_channel + velo_channels:
                  velo_3d = bbox_pred[:, start_channel : start_channel + velo_channels]
        loc_3d = decode_location_torch(points_filt, offsets_2d, depths, cam2img_torch, scale_factor_torch, img_shape_for_decode)
        if dir_cls_pred_filt is None:
            dir_scores = torch.zeros(loc_3d.shape[0], dtype=torch.long, device=torch_device)
        else:
            dir_scores = torch.max(dir_cls_pred_filt, dim=-1)[1]
        temp_bbox_parts = [loc_3d, dims_3d, rotsin]
        if velo_3d is not None:
             temp_bbox_parts.append(velo_3d)
        temp_bbox_for_yaw = torch.cat(temp_bbox_parts, dim=1)
        if temp_bbox_for_yaw.shape[1] < 7:
             continue
        centers2d_for_yaw = points_filt - offsets_2d
        if centers2d_for_yaw.shape[1] < 2:
             continue
        decoded_bbox_tensor = decode_yaw_official_style(
            temp_bbox_for_yaw, centers2d_for_yaw, dir_scores, dir_offset, cam2img_torch
        )
        final_decoded_box = decoded_bbox_tensor[:, :7]
        if pred_velo and decoded_bbox_tensor.shape[1] >= 9:
            final_decoded_box = torch.cat([final_decoded_box, decoded_bbox_tensor[:, 7:9]], dim=1)
        mlvl_bboxes_decoded.append(final_decoded_box)
        mlvl_scores_processed.append(scores_filtered)
        mlvl_centerness_processed.append(centerness_filtered)
        if mlvl_dir_scores_processed is not None:
             mlvl_dir_scores_processed.append(dir_scores)

    if not mlvl_bboxes_decoded:
        return empty_result.copy()
    bboxes_all_levels = torch.cat(mlvl_bboxes_decoded)
    scores_all_levels = torch.cat(mlvl_scores_processed)
    centerness_all_levels = torch.cat(mlvl_centerness_processed)
    dir_scores_all_levels = torch.cat(mlvl_dir_scores_processed) if mlvl_dir_scores_processed is not None else None
    valid_mask = torch.isfinite(bboxes_all_levels).all(dim=1) & \
                 torch.isfinite(scores_all_levels).all(dim=1) & \
                 torch.isfinite(centerness_all_levels)
    if dir_scores_all_levels is not None:
         valid_mask &= torch.isfinite(dir_scores_all_levels)
    if not valid_mask.all():
        bboxes_all_levels = bboxes_all_levels[valid_mask]
        scores_all_levels = scores_all_levels[valid_mask]
        centerness_all_levels = centerness_all_levels[valid_mask]
        if dir_scores_all_levels is not None:
            dir_scores_all_levels = dir_scores_all_levels[valid_mask]
    if bboxes_all_levels.shape[0] == 0:
        return empty_result.copy()
    mlvl_nms_scores = scores_all_levels * centerness_all_levels[:, None]
    padding = mlvl_nms_scores.new_zeros(mlvl_nms_scores.shape[0], 1)
    mlvl_scores_for_nms = torch.cat([mlvl_nms_scores, padding], dim=1)
    bev_xywhr = bboxes_all_levels[:, [0, 2, 3, 5, 6]]
    bboxes_for_nms = xywhr_to_xyxyr(bev_xywhr)
    bboxes_to_keep = bboxes_all_levels[:, :9] if bboxes_all_levels.shape[1] > 7 else bboxes_all_levels[:, :7]
    try:
        final_bboxes_tensor, final_scores_tensor, final_labels_tensor = box3d_multiclass_nms(
            mlvl_bboxes=bboxes_to_keep, mlvl_bboxes_for_nms=bboxes_for_nms,
            mlvl_scores=mlvl_scores_for_nms, score_thr=score_thr, max_num=max_per_img,
            cfg=test_cfg, mlvl_dir_scores=dir_scores_all_levels
        )
    except Exception as e:
        return empty_result.copy()
    final_bboxes_np = final_bboxes_tensor.cpu().numpy()
    final_scores_np = final_scores_tensor.cpu().numpy()
    final_labels_np = final_labels_tensor.cpu().numpy()
    return {'bboxes_3d': final_bboxes_np, 'scores_3d': final_scores_np, 'labels_3d': final_labels_np}


def decode_bboxes(priors, bbox_preds):
    xys = (bbox_preds[..., :2] * priors[:, 2:]) + priors[:, :2]
    whs = np.exp(bbox_preds[..., 2:]) * priors[:, 2:]

    tl_x = xys[..., 0] - whs[..., 0] / 2
    tl_y = xys[..., 1] - whs[..., 1] / 2
    br_x = xys[..., 0] + whs[..., 0] / 2
    br_y = xys[..., 1] + whs[..., 1] / 2

    decoded_bboxes = np.stack([tl_x, tl_y, br_x, br_y], axis=-1)
    return decoded_bboxes

def bbox_postprocess(results, rescale= True, with_nms = True, scale_factor = (1.0, 1.0), nms_thr: float = 0.45):

    if rescale:
    # Ensure scale_factor is not None
        assert scale_factor is not None, "Scale factor cannot be None when rescaling."

    # Rescale bounding boxes
    scale_factor_array = np.array(scale_factor).reshape(1, -1)
    results['bboxes'] /= np.tile(scale_factor_array, (1, 2))

    if with_nms and len(results['bboxes']) > 0:
        # Perform Non-Maximum Suppression (NMS)
        keep_idxs = nms(
            results['bboxes'], results['scores'], results['labels'], nms_thr,  class_agnostic
        )

        # Filter results based on NMS indices
        results = {key: value[keep_idxs] for key, value in results.items()}

        results['scores'] = results['scores']  # Scores are already filtered
        results['bboxes'] = results['bboxes']  # Bboxes are already filtered

    return results

def nms(boxes, scores, idxs, nms_thr, class_agnostic=False):
    """
    Performs Non-Maximum Suppression (NMS) with optional class-aware processing.
    
    Args:
        boxes (numpy.ndarray): Bounding boxes of shape (N, 4).
        scores (numpy.ndarray): Confidence scores of shape (N,).
        idxs (numpy.ndarray): Class indices of shape (N,).
        nms_thr (float): IoU threshold for NMS.
        class_agnostic (bool): If True, applies NMS across all classes; otherwise, per class.
    
    Returns:
        keep (list): Indices of the selected boxes after NMS.
    """
    if class_agnostic:
        return class_agnostic_nms(boxes, scores, nms_thr)
    
    keep = []
    unique_classes = np.unique(idxs)
    
    for cls in unique_classes:
        cls_mask = idxs == cls
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        
        cls_keep = class_agnostic_nms(cls_boxes, cls_scores, nms_thr)
        keep.extend(np.where(cls_mask)[0][cls_keep])
    
    return keep

def class_agnostic_nms(boxes, scores, nms_thr):
    """Performs NMS without considering class labels."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    
    return keep

def postprocess_without_attrs(cls_scores, bbox_preds,objectnesses,  rescale=True, with_nms=True, score_thr=0.1, nms_thr=0.45, scale_factor=(1.0 ,1.0)):
    
    
    assert len(cls_scores) == len(bbox_preds) == len(objectnesses)
    num_imgs = 1
    # num_classes = len(TRLS_CLASSES)
    num_classes = 5
    cls_out_channels = num_classes
    # attribute_classes = sum([len(x) for x in TRLS_ATTRIBUTES.values()])
    strides = [8, 16, 32]
    
    featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]  # (H, W) sizes of feature maps
    # print(featmap_sizes)
    # exit(1)
    # Generate priors for all levels
    priors = []
    for (hsize, wsize), stride in zip(featmap_sizes, strides):
        xv = np.arange(wsize)
        yv = np.arange(hsize)
        grid_x, grid_y = np.meshgrid(xv, yv, indexing='xy')
        grid = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)  # Shape: (N, 2)
        
        # Append center_x, center_y and width, height (stride, stride)
        priors_level = np.concatenate([grid * stride, np.full((grid.shape[0], 2), stride)], axis=-1)  # Shape: (N, 4)
        priors.append(priors_level)

    priors = np.concatenate(priors, axis=0)  # Shape: (total_points, 4)

    # for i, cls_score in enumerate(cls_scores):
    #     print(f"\nShape of cls_scores[{i}]: {cls_score.shape}")
    #     print(cls_score.transpose(0, 2, 3, 1).shape)


    flatten_cls_scores = [
    cls_score.transpose(0, 2, 3, 1).reshape(num_imgs, -1, cls_out_channels)
    for cls_score in cls_scores
    ]
    # for i, cls_score in enumerate(flatten_cls_scores):
    #     print(f"Shape of cls_scores[{i}]: {cls_score.shape}")

    # flatten_attr_scores = [
    # attr_score.transpose(0, 2, 3, 1).reshape(num_imgs, -1, attribute_classes)
    # for attr_score in attr_scores
    # ]

    flatten_bbox_preds = [
    bbox_pred.transpose(0, 2, 3, 1).reshape(num_imgs, -1, 4)
    for bbox_pred in bbox_preds
    ]


    flatten_objectness = [
    objectness.transpose(0, 2, 3, 1).reshape(num_imgs, -1)
    for objectness in objectnesses
    ]

    flatten_cls_scores = np.concatenate(flatten_cls_scores, axis=1)
    # print("* shape of flatten_cls_scores", flatten_cls_scores.shape)
    flatten_cls_scores = 1 / (1 + np.exp(-flatten_cls_scores))  # Applying sigmoid

    # flatten_attr_scores = np.concatenate(flatten_attr_scores, axis=1)
    # flatten_attr_scores = 1 / (1 + np.exp(-flatten_attr_scores))  # Applying sigmoid

    flatten_bbox_preds = np.concatenate(flatten_bbox_preds, axis=1)

    flatten_objectness = np.concatenate(flatten_objectness, axis=1)
    flatten_objectness = 1 / (1 + np.exp(-flatten_objectness))  # Applying sigmoid
    flatten_bboxes = decode_bboxes(priors, flatten_bbox_preds)

    result_list = []

    # Iterate over images (assuming there's only 1 image in this case)
    for img_id in range(1):
        # Get the max scores and labels
        max_scores = np.max(flatten_cls_scores[img_id], axis=1)
        # print("shape of max_scores without attrs", max_scores.shape)
        labels = np.argmax(flatten_cls_scores[img_id], axis=1)

        # max_attrs = []

        # for flatten_attr in flatten_attr_scores[img_id]:
        #     single_max_attr = []
        #     start_idx = 0

        #     for attr_name, options in TRLS_ATTRIBUTES.items():
        #         # Get the number of options for the current attribute
        #         num_options = len(options)

            #     # Extract the scores for the current attribute
            #     attr_scores = flatten_attr[start_idx:start_idx + num_options]

            #     # Calculate the max score and the corresponding index
            #     max_score = np.max(attr_scores)
            #     attr = np.argmax(attr_scores)

            #     # Append the max score and corresponding attribute option
            #     single_max_attr.append(attr)

            #     # Update the start index for the next attribute
            #     start_idx += num_options

            # single_max_attr = np.array(single_max_attr)
            # max_attrs.append(single_max_attr)

        # max_attrs = np.stack(max_attrs)

        # Compute valid mask
        valid_mask = (flatten_objectness[img_id] * max_scores) >= score_thr

        # Apply the valid mask
        filtered_bboxes = flatten_bboxes[img_id][valid_mask]
        filtered_scores = (max_scores[valid_mask] * flatten_objectness[img_id][valid_mask])
        filtered_labels = labels[valid_mask]
        # filtered_attrs = max_attrs[valid_mask]

        # Collect results for the current image
        results = {
            "bboxes": filtered_bboxes,
            "scores": filtered_scores,
            "labels": filtered_labels
        }

        # Post-process the results
        processed_results = bbox_postprocess(
            results=results,
            rescale=rescale,
            with_nms=with_nms,
            scale_factor=scale_factor,
            nms_thr=nms_thr
        )

        result_list.append(processed_results)
    return result_list


def format_kitti_annotation_onnx(
    results: Dict[str, np.ndarray],
    metainfo: Dict,
    class_names: List[str],
    sample_idx: int
) -> Dict[str, Any]:
    anno = {
        'name': [], 'truncated': [], 'occluded': [], 'alpha': [],
        'bbox': [], 'dimensions': [], 'location': [], 'rotation_y': [], 'score': [],
        'sample_idx': []
    }
    empty_anno = {
        'name': np.array([], dtype='<U10'), 'truncated': np.array([], dtype=np.float64),
        'occluded': np.array([], dtype=np.int64), 'alpha': np.array([], dtype=np.float64),
        'bbox': np.zeros((0, 4), dtype=np.float64), 'dimensions': np.zeros((0, 3), dtype=np.float64),
        'location': np.zeros((0, 3), dtype=np.float64), 'rotation_y': np.array([], dtype=np.float64),
        'score': np.array([], dtype=np.float64), 'sample_idx': np.array([sample_idx], dtype=np.int64)
    }
    bboxes_3d = results.get('bboxes_3d', np.zeros((0, 7)))
    scores_3d = results.get('scores_3d', np.array([]))
    labels_3d = results.get('labels_3d', np.array([]))
    num_dets = bboxes_3d.shape[0]
    if num_dets == 0:
        return empty_anno
    if bboxes_3d.shape[1] < 7:
        return empty_anno
    if not (len(scores_3d) == num_dets and len(labels_3d) == num_dets):
        return empty_anno
    if np.any(np.isnan(bboxes_3d[:, :7])) or np.any(np.isinf(bboxes_3d[:, :7])) or \
       np.any(np.isnan(scores_3d)) or np.any(np.isinf(scores_3d)):
        valid_mask = np.isfinite(bboxes_3d[:, :7]).all(axis=1) & np.isfinite(scores_3d)
        bboxes_3d = bboxes_3d[valid_mask]
        scores_3d = scores_3d[valid_mask]
        labels_3d = labels_3d[valid_mask]
        num_dets = bboxes_3d.shape[0]
        if num_dets == 0: return empty_anno
    locations = bboxes_3d[:, 0:3]
    dims = bboxes_3d[:, 3:6]
    kitti_dims = dims[:, [1, 2, 0]]
    rotations_y = bboxes_3d[:, 6]
    alpha = rotations_y - np.arctan2(locations[:, 0], locations[:, 2] + 1e-8)
    alpha = limit_period_np(alpha, offset=0.5, period=2 * np.pi)
    cam2img = metainfo.get('cam2img')
    img_h, img_w = metainfo.get('pad_shape', metainfo.get('img_shape', (0,0)))
    bboxes_2d = np.zeros((num_dets, 4), dtype=np.float64)
    if cam2img is not None and img_h > 0 and img_w > 0:
        try:
            corners_3d_cam = center_to_corner_box3d_np(centers=locations, dims=dims, angles=rotations_y, origin=0.5)
            if corners_3d_cam.size > 0:
                proj_mat = cam2img[:3, :4] if cam2img.shape[0] >=3 and cam2img.shape[1] >= 4 else None
                if proj_mat is not None:
                    corners_2d = points_img2cam_np(corners_3d_cam, proj_mat)
                    min_xy = np.min(corners_2d, axis=1)
                    max_xy = np.max(corners_2d, axis=1)
                    min_x = np.maximum(0.0, min_xy[:, 0])
                    min_y = np.maximum(0.0, min_xy[:, 1])
                    max_x = np.minimum(img_w - 1.0, max_xy[:, 0])
                    max_y = np.minimum(img_h - 1.0, max_xy[:, 1])
                    bboxes_2d = np.stack([min_x, min_y, max_x, max_y], axis=1)
                    valid_mask = (locations[:, 2] > 0.1) & \
                                 (bboxes_2d[:, 2] > bboxes_2d[:, 0]) & \
                                 (bboxes_2d[:, 3] > bboxes_2d[:, 1]) & \
                                 ~np.isnan(bboxes_2d).any(axis=1) & \
                                 ~np.isinf(bboxes_2d).any(axis=1)
                    if not np.all(valid_mask):
                        bboxes_3d = bboxes_3d[valid_mask]; scores_3d = scores_3d[valid_mask]; labels_3d = labels_3d[valid_mask]
                        locations = locations[valid_mask]; kitti_dims = kitti_dims[valid_mask]; rotations_y = rotations_y[valid_mask]
                        alpha = alpha[valid_mask]; bboxes_2d = bboxes_2d[valid_mask]
                        num_dets = bboxes_3d.shape[0]
                        if num_dets == 0: return empty_anno
        except Exception as e:
            pass
    for i in range(num_dets):
        label_idx = int(labels_3d[i])
        name = class_names[label_idx] if 0 <= label_idx < len(class_names) else f"Unknown_{label_idx}"
        anno['name'].append(name); anno['truncated'].append(0.0); anno['occluded'].append(0)
        anno['alpha'].append(alpha[i]); anno['bbox'].append(bboxes_2d[i]); anno['dimensions'].append(kitti_dims[i])
        anno['location'].append(locations[i]); anno['rotation_y'].append(rotations_y[i])
        anno['score'].append(scores_3d[i]); anno['sample_idx'].append(sample_idx)
    anno['name'] = np.array(anno['name'], dtype='<U10'); anno['truncated'] = np.array(anno['truncated'], dtype=np.float64)
    anno['occluded'] = np.array(anno['occluded'], dtype=np.int64); anno['alpha'] = np.array(anno['alpha'], dtype=np.float64)
    anno['bbox'] = np.array(anno['bbox'], dtype=np.float64).reshape(-1, 4)
    anno['dimensions'] = np.array(anno['dimensions'], dtype=np.float64).reshape(-1, 3)
    anno['location'] = np.array(anno['location'], dtype=np.float64).reshape(-1, 3)
    anno['rotation_y'] = np.array(anno['rotation_y'], dtype=np.float64)
    anno['score'] = np.array(anno['score'], dtype=np.float64)
    anno['sample_idx'] = np.array(anno['sample_idx'], dtype=np.int64)
    return anno

def save_results_to_txt(all_results_with_paths: List[Tuple[str, Dict]], output_path: str):
    with open(output_path, 'w') as f:
        print(f"Saving {len(all_results_with_paths)} formatted results to {output_path}...")
        for img_path, det_anno in track_iter_progress(all_results_with_paths):
            sample_idx = det_anno['sample_idx'][0] if len(det_anno.get('sample_idx', [])) > 0 else -1
            f.write(f"# --- SAMPLE INDEX: {sample_idx} ---\n")
            f.write(f"# IMAGE PATH: {img_path}\n")
            num_dets = len(det_anno['name'])
            if num_dets == 0:
                f.write("# (No detections)\n\n")
            else:
                for i in range(num_dets):
                    line = f"{det_anno['name'][i]} " \
                           f"{det_anno['truncated'][i]:.2f} " \
                           f"{det_anno['occluded'][i]} " \
                           f"{det_anno['alpha'][i]:.4f} " \
                           f"{det_anno['bbox'][i, 0]:.2f} " \
                           f"{det_anno['bbox'][i, 1]:.2f} " \
                           f"{det_anno['bbox'][i, 2]:.2f} " \
                           f"{det_anno['bbox'][i, 3]:.2f} " \
                           f"{det_anno['dimensions'][i, 0]:.3f} " \
                           f"{det_anno['dimensions'][i, 1]:.3f} " \
                           f"{det_anno['dimensions'][i, 2]:.3f} " \
                           f"{det_anno['location'][i, 0]:.3f} " \
                           f"{det_anno['location'][i, 1]:.3f} " \
                           f"{det_anno['location'][i, 2]:.3f} " \
                           f"{det_anno['rotation_y'][i]:.4f} " \
                           f"{det_anno['score'][i]:.6f}\n"
                    f.write(line)
                f.write("\n")
    print(f"Formatted results saved to {output_path}")

def parse_args():
    parser = argparse.ArgumentParser(description='FCOS3D ONNX Inference with Postprocessing')
    parser.add_argument('--config', default=ONNX_COMPATIBLE_CONFIG_PATH, help='Path to the model config file')
    parser.add_argument('--pkl', default=DEFAULT_KITTI_GT_PKL, help='Path to KITTI info pickle')
    parser.add_argument('--data-root', default=DEFAULT_DATA_ROOT, help='Root directory for dataset images')
    parser.add_argument('--onnx-model', default=ONNX_MODEL_PATH, help='Path to the ONNX model file')
    parser.add_argument('--onnx-raw-preds-dir', default=DEFAULT_ONNX_RAW_PREDS_DIR, help='Directory to save ONNX raw prediction NPY files')
    parser.add_argument('--onnx-output-txt', default=DEFAULT_ONNX_OUTPUT_TXT_FILE, help='Output text file for formatted ONNX results')
    parser.add_argument('--input-height', type=int, default=896, help="Target input height for ONNX model (used by preprocess)")
    parser.add_argument('--input-width', type=int, default=1600, help="Target input width for ONNX model (used by preprocess)")
    parser.add_argument('--device', default=DEVICE, help='Device for post-processing PyTorch ops (e.g., cuda:0 or cpu)')
    parser.add_argument('--pred-attrs', action='store_true', help='Set if the model predicts attributes and they are in the ONNX output')
    parser.add_argument('--num-samples', type=int, default=0, help='Limit number of samples to run (default: all)')
    args = parser.parse_args()
    return args

def visualize(image_path, output_path, results):
    image = cv2.imread(image_path)
    
    for result in results:
        boxes = result['bboxes']
        scores = result['scores']
        cls_ids = result['labels']
                
        for i in range(len(boxes)):
            box = boxes[i]
            cls_id = int(cls_ids[i])
            score = scores[i]
            if score < 0.3:
                continue
            
            x0, y0, x1, y1 = map(int, box)
            color = (0, 255, 0)  # Default color for bounding box
            label = f"{CLASS_NAMES[cls_id]} {score * 100:.1f}%"

            # Adjust text placement dynamically
            text_y = y0 - 5 if y0 > 20 else y1 + 15  
            
            # Draw the bounding box
            cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
            
            # Draw the label text with a background for readability
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x0, text_y - text_h - 2), (x0 + text_w, text_y + baseline), color, -1)  # Background
            cv2.putText(image, label, (x0, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    cv2.imwrite(output_path, image)

def evaluate_metrics(dataset_trls_results, dataset_gt):
    """
    Evaluate detection metrics (recall, precision, mAP) for predictions against ground truth
    
    Args:
        dataset_trls_results: List of prediction dictionaries
        dataset_gt: List of ground truth dictionaries
    """
    def compute_iou(box1, box2):
        """Compute IoU between two bounding boxes"""
        x1, y1, x2, y2 = box1
        x1g, y1g, x2g, y2g = box2
        
        # Compute intersection
        xi1 = max(x1, x1g)
        yi1 = max(y1, y1g) 
        xi2 = min(x2, x2g)
        yi2 = min(y2, y2g)
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Compute union
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x2g - x1g) * (y2g - y1g)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0

        
    IOU_THRESHOLD = 0.5

    tp_dict = defaultdict(list)
    fp_dict = defaultdict(list)
    scores_dict = defaultdict(list)
    gt_counts = defaultdict(int)

    # Process each image
    for pred, gt in zip(dataset_trls_results, dataset_gt):
        pred = pred[0]
        pred_boxes = pred["bboxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]

        gt_boxes = gt["bboxes"]
        gt_labels = gt["labels"]

        matched_gt = set()

        for p_box, p_label, p_score in zip(pred_boxes, pred_labels, pred_scores):
            best_iou = 0
            best_gt_idx = -1

            for j, (g_box, g_label) in enumerate(zip(gt_boxes, gt_labels)):
                if g_label == p_label:
                    iou = compute_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

            if best_iou >= IOU_THRESHOLD and best_gt_idx not in matched_gt:
                tp_dict[p_label].append(1)
                fp_dict[p_label].append(0)
                matched_gt.add(best_gt_idx)
            else:
                tp_dict[p_label].append(0)
                fp_dict[p_label].append(1)

            scores_dict[p_label].append(p_score)

        for g_label in gt_labels:
            gt_counts[g_label] += 1

    # === Compute COCO-style AP ===
    cls_precision = {}
    cls_recall = {}
    cls_ap = {}

    for cls in gt_counts.keys():
        if len(tp_dict[cls]) == 0:
            cls_precision[cls] = 0.0
            cls_recall[cls] = 0.0
            cls_ap[cls] = {
                'precision': 0.0,
                'recall': 0.0,
                'AP': 0.0
            }
            continue

        scores = np.array(scores_dict[cls])
        sort_idx = np.argsort(-scores)

        tp = np.array(tp_dict[cls])[sort_idx]
        fp = np.array(fp_dict[cls])[sort_idx]

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)

        recall = cum_tp / (gt_counts[cls] + 1e-8)
        precision = cum_tp / (cum_tp + cum_fp + 1e-8)

        # COCO-style integration
        recall = np.concatenate(([0.0], recall, [1.0]))
        precision = np.concatenate(([1.0], precision, [0.0]))

        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])

        recall_changes = np.where(recall[1:] != recall[:-1])[0]
        ap = np.sum((recall[recall_changes + 1] - recall[recall_changes]) * precision[recall_changes + 1])

        cls_precision[cls] = precision[-2]
        cls_recall[cls] = recall[-2]
        cls_ap[cls] = {
            'precision': cls_precision[cls],
            'recall': cls_recall[cls],
            'AP': ap
        }

    # === Final metrics ===
    mAP50 = np.mean([v['AP'] for v in cls_ap.values()]) if cls_ap else 0.0
    total_gt = sum(gt_counts.values())

    metrics = {
        'per_class': cls_ap,
        'mAP': mAP50
    }

    # === Output ===
    print(f"Total GT annotations: {total_gt}")
    print(f"mAP@0.5 (COCO-style): {metrics['mAP']:.4f}")

    print("\nPer-class metrics:")
    print("+----------+-----------+--------+--------+")
    print("| Category | Precision | Recall | AP@0.5 |")
    print("+----------+-----------+--------+--------+")
    for cls, values in metrics['per_class'].items():
        print(f"| {CLASS_NAMES[cls]:<8} | {values['precision']:^9.3f} | {values['recall']:^6.3f} | {values['AP']:^6.3f} |")
    print("+----------+-----------+--------+--------+")
    
def main():
    args = parse_args()
    onnx_raw_preds_save_dir = args.onnx_raw_preds_dir
    os.makedirs(onnx_raw_preds_save_dir, exist_ok=True)
    print(f"ONNX raw NPY predictions will be saved to: {onnx_raw_preds_save_dir}")
    print(f"Formatted ONNX KITTI results will be saved to: {args.onnx_output_txt}")

    try:
        model_cfg = Config.fromfile(args.config)
    except Exception as e:
        print(f"Error loading model config file {args.config}: {e}")
        return

    try:
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        if args.device == 'cpu': providers = ['CPUExecutionProvider']
        ort_session = onnxruntime.InferenceSession(args.onnx_model, providers=providers)
        print(f"ONNX model loaded. Using provider: {ort_session.get_providers()[0]}")
    except Exception as e:
        print(f"Error loading ONNX model: {e}"); import traceback; traceback.print_exc(); return
    
    
    dataset_gt = []
    dataset_trls_results = []
    
    try:
        gt_data = load(args.pkl)
        samples = gt_data.get('data_list', []) or gt_data.get('infos', [])
        if not samples: print(f"Error: No samples in {args.pkl}."); return
        print(f"Processing {len(samples)} samples.")
        if args.num_samples > 0:
            samples = samples[:args.num_samples]
    except Exception as e:
        print(f"Error loading pickle {args.pkl}: {e}"); return

    for sample in samples:
        instances = sample['tlr_info'].get('instances', {})
        gt_instances = {
            "bboxes": [],
            "labels": []
        }
        for instance in instances:
            if 'bbox' in instance:
                bbox = instance['bbox']
                if isinstance(bbox, list) and len(bbox) == 4:
                    bbox = np.array(bbox, dtype=np.float32)
                    gt_instances['bboxes'].append(bbox)
                elif isinstance(bbox, np.ndarray) and bbox.shape == (4,):
                    gt_instances['bboxes'].append(bbox)
                else:
                    print(f"Warning: Invalid bbox format in instance {instance}. Expected list or 1D array of length 4.")
            else:
                print(f"Warning: No bbox found in instance {instance}.")
            if 'bbox_label' in instance:
                label = instance['bbox_label']
                if isinstance(label, int):
                    gt_instances['labels'].append(label)
                else:
                    print(f"Warning: Invalid label format in instance {instance}. Expected string.")
            else:
                print(f"Warning: No label found in instance {instance}.")
        dataset_gt.append(gt_instances)

    num_fpn_levels = model_cfg.model.neck.num_outs
    
    onnx_singular_output_types = ['cls_score', 'bbox_pred', 'dir_cls_pred']
    if args.pred_attrs:
        onnx_singular_output_types.append('attr_pred')
    onnx_singular_output_types.append('centerness')

    onnx_flat_output_names = []
    for type_name in onnx_singular_output_types:
        for i in range(num_fpn_levels):
            onnx_flat_output_names.append(f"{type_name}_fpn{i}")
    
    all_onnx_results_with_paths = []
    num_errors = 0
    empty_anno_format = format_kitti_annotation_onnx({}, {}, CLASS_NAMES, -1)

    for idx, sample in enumerate(track_iter_progress(samples)):
        current_img_meta = None
        img_path_for_error_msg = "UNKNOWN_PATH"
        current_empty_anno = empty_anno_format.copy()
        current_empty_anno['sample_idx'] = np.array([idx], dtype=np.int64)

        try:
            img_info = sample.get('image', None)
            if img_info is None:
                cam_key = 'CAM2'
                if cam_key: img_info = sample['images'][cam_key]
                else: num_errors += 1; all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno)); continue
            img_path_rel = img_info.get('img_path', '')
            if not img_path_rel: num_errors += 1; all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno)); continue
            img_path_for_error_msg = os.path.join(args.data_root, img_path_rel) if not os.path.isabs(img_path_rel) else img_path_rel
            cam_key_options = ['cam2img', 'cam_intrinsic', 'P2']
            cam_intr_key = next((k for k in cam_key_options if k in img_info), None)
            cam_intr_data = None
            if cam_intr_key: cam_intr_data = img_info[cam_intr_key]
            elif 'calib' in sample and 'P2' in sample['calib']: cam_intr_data = sample['calib']['P2']
            else: num_errors += 1; all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno)); continue
            cam2img_np = np.array(cam_intr_data, dtype=np.float32)
            preprocessed_data = preprocess_fcos_for_onnx(img_path_for_error_msg, cam2img_np, model_cfg, args.input_height, args.input_width)
            if preprocessed_data is None: num_errors += 1; all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno)); continue
            
            onnx_input_tensor_np = preprocessed_data['onnx_input']
            current_img_meta = preprocessed_data['img_meta']
            
            input_feed = {ort_session.get_inputs()[0].name: onnx_input_tensor_np}
            onnx_raw_outputs_flat_list_np = ort_session.run(None, input_feed)

            
            output_names = [o.name for o in ort_session.get_outputs()]
            onnx_outputs = {
                name: arr for name, arr in zip(output_names, onnx_raw_outputs_flat_list_np)
            }
            
            trls_onnx_output = onnx_raw_outputs_flat_list_np[20:]
            onnx_raw_outputs_flat_list_np = onnx_raw_outputs_flat_list_np[:20]
            
            # for out in ort_session.get_outputs():
            #     print("Output name:", out.name, " | Shape:", out.shape, " | Type:", out.type)

            # exit(1)
            
            
            image_path = img_path_for_error_msg

            # for k, v in onnx_outputs.items():
            #     print(f"ONNX output - {k}: value {v}")
            # print(f"\n=== Sample {idx}: {image_path} ===")
            
            # for i in trls_onnx_output:
            #     print(i.shape)
            # exit(1)
            trls_head_result = postprocess_without_attrs([onnx_outputs['trl_conv_cls_0'],onnx_outputs['trl_conv_cls_1'],onnx_outputs['trl_conv_cls_2']],[onnx_outputs['trl_conv_reg_0'],onnx_outputs['trl_conv_reg_1'], onnx_outputs['trl_conv_reg_2']], [onnx_outputs['trl_conv_obj_0'],onnx_outputs['trl_conv_obj_1'],onnx_outputs['trl_conv_obj_2'] ], scale_factor=current_img_meta['scale_factor'])
            # trls_head_result = postprocess_without_attrs(trls_onnx_output[0:3], trls_onnx_output[3:6], trls_onnx_output[6:9], scale_factor=current_img_meta['scale_factor'])
            # print("\ntrls_head_result: ", trls_head_result)
            # print("="*20)
            # exit(1)
            dataset_trls_results.append(trls_head_result)
            
            # output_path = os.path.dirname(DEFAULT_ONNX_OUTPUT_TXT_FILE)
            # os.makedirs(os.path.join(output_path, "vis"), exist_ok=True)
            # print("output_path: ", output_path)
            # visualize(image_path, os.path.join(output_path, "vis", os.path.basename(image_path)), trls_head_result)
            # exit(1)
            # if len(onnx_raw_outputs_flat_list_np) != len(onnx_flat_output_names):
            #     print(f"Warn: Mismatch! Expected {len(onnx_flat_output_names)} ONNX outputs, got {len(onnx_raw_outputs_flat_list_np)} for sample {idx}.")
            #     num_errors += 1; all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno)); continue
            
            onnx_outputs_by_flat_name = dict(zip(onnx_flat_output_names, onnx_raw_outputs_flat_list_np))
            structured_predictions_for_npy_save = {}
            structured_predictions_for_postproc = {}
            
            pytorch_target_keys_plural = ['cls_scores', 'bbox_preds', 'dir_cls_preds', 'attr_preds', 'centernesses']
            onnx_singular_to_pytorch_plural_map = {
                'cls_score': 'cls_scores', 'bbox_pred': 'bbox_preds',
                'dir_cls_pred': 'dir_cls_preds', 'attr_pred': 'attr_preds',
                'centerness': 'centernesses'
            }

            for target_pytorch_key in pytorch_target_keys_plural:
                corresponding_onnx_singular_type = next((s_type for s_type, p_key in onnx_singular_to_pytorch_plural_map.items() if p_key == target_pytorch_key), None)
                
                fpn_level_arrays = []
                is_active_type = corresponding_onnx_singular_type and corresponding_onnx_singular_type in onnx_singular_output_types
                
                if is_active_type:
                    for i in range(num_fpn_levels):
                        onnx_fpn_output_name = f"{corresponding_onnx_singular_type}_fpn{i}"
                        if onnx_fpn_output_name in onnx_outputs_by_flat_name:
                            raw_array = onnx_outputs_by_flat_name[onnx_fpn_output_name]
                            processed_array = raw_array[0] if raw_array.shape[0] == 1 else raw_array 
                            if raw_array.shape[0] > 1: print(f"Warn: ONNX out '{onnx_fpn_output_name}' batch {raw_array.shape[0]} > 1. Using [0].")
                            fpn_level_arrays.append(processed_array)
                        else:
                            fpn_level_arrays.append(None)
                else: 
                     fpn_level_arrays = [None] * num_fpn_levels
                
                structured_predictions_for_npy_save[target_pytorch_key] = fpn_level_arrays
                structured_predictions_for_postproc[target_pytorch_key] = fpn_level_arrays


            base_name = os.path.splitext(os.path.basename(img_path_for_error_msg))[0]
            npy_filename = f"{base_name}_onnx_raw_preds_{idx:06d}.npy"
            npy_save_path = os.path.join(onnx_raw_preds_save_dir, npy_filename)
            np.save(npy_save_path, structured_predictions_for_npy_save)

            postprocessed_results = postprocess_fcos3d_onnx(
                structured_predictions_for_postproc,
                current_img_meta,
                model_cfg,
                device_str=args.device
            )
            
            det_anno = format_kitti_annotation_onnx(
                postprocessed_results,
                current_img_meta,
                CLASS_NAMES,
                idx
            )
            all_onnx_results_with_paths.append((img_path_for_error_msg, det_anno))

        except Exception as e_main_loop:
            print(f"\n--- Error processing sample {idx} (img: {img_path_for_error_msg}) with ONNX ---")
            import traceback; traceback.print_exc()
            print(f"Error details: {e_main_loop}")
            all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
            num_errors += 1
            continue

    print(f"\nFinished ONNX processing for {len(samples)} samples.")
    if num_errors > 0: print(f"Encountered {num_errors} errors during ONNX processing.")
    
    if all_onnx_results_with_paths:
        try:
            save_results_to_txt(all_onnx_results_with_paths, args.onnx_output_txt)
        except Exception as e_txt:
            print(f"Error saving formatted ONNX results to {args.onnx_output_txt}: {e_txt}")
    
    evaluate_metrics(dataset_trls_results, dataset_gt)   
    print("Script finished.")

if __name__ == "__main__":
    main()


# +----------+-----------+--------+--------+
# | Category | Precision | Recall | AP@0.5 |
# +----------+-----------+--------+--------+
# | yellow   |   0.000   | 0.000  | 0.000  |
# | off      |   0.646   | 0.590  | 0.509  |
# | red      |   0.800   | 0.877  | 0.845  |
# | green    |   0.716   | 0.716  | 0.631  |
# +----------+-----------+--------+--------+