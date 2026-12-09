import os
import time
import cv2
import yaml 
import numpy as np
import onnxruntime
import json
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import random

IMG_NORM_CFG = dict(
    mean=[103.530, 116.280, 123.675],
    std=[1.0, 1.0, 1.0],
    to_rgb=False,
)

onnx_keys = [
        "laneline_field", 
        "attributes",
        "heat_nms_weight_by_relu6_proposal_heatmap",
        "heat_nms_weight_by_relu6_line_mask", 
        "sigmoid_proposal_offset", 
        "sigmoid_line_mask", 
        "laneline_vec_field", 
        "roadside_vec_field",
        "field_pass_simp_laneline_inv_vector_field", 
        "scale_length_roadside_length"]


def get_images_paths(yaml_content):
    gt_pth = yaml_content["path_gt"]
    if os.path.exists(gt_pth):
        img_paths, img_prefixes = [], []
        with open(gt_pth, "r") as infile:
            data = [json.loads(line) for line in infile]

        for s in data:
            im_name = s['image_path']
            im_prefix = s['img_prefix']
            im_path =os.path.join(im_prefix, "filename", im_name)
            if im_path not in img_paths:
                img_paths.append(im_path)
                img_prefixes.append(os.path.join(im_prefix, 'filename'))
            else:
                # skip duplicate paths
                continue
        print(f"total images: {len(img_paths)}")
        return img_paths, img_prefixes
    else:
        raise FileNotFoundError(f"Ground truth file not found at {gt_pth}")

def get_images_paths_old():
    """Load a sorted list of images' paths"""

    img_prefix = "/data24t_1/owais.tahir/data/large_new_data_cropped_combined_test/filename/" #change
    img_paths = os.listdir(img_prefix)
    #img_paths = img_paths[0:5] #remove
    img_paths = [f for f in img_paths if f.endswith(".jpg") or f.endswith(".png")]
    full_paths = [os.path.join(img_prefix, i) for i in img_paths]
    sorted_paths = sorted(full_paths)
    
    return sorted_paths
  
def get_yaml_config():
    with open("./config.yaml", "r", encoding="utf-8") as f:
        cfg = f.read()
        yaml_content = yaml.safe_load(cfg)
    
    return yaml_content
  
def parse_roi(W, H, l=0.0, t=1 / 6, r=1.0, b=2 / 3):
    l = W * l if l <= 1 else l
    t = H * t if t <= 1 else t
    r = W * r if r <= 1 else r
    b = H * b if b <= 1 else b
    l, t, r, b = map(int, [l, t, r, b])
    assert 0 <= l and r <= W
    assert 0 <= t and b <= H
    return l, t, r, b

def denormalize(img, mean, std, to_rgb=True):
    img = img.copy().astype(np.float32)
    assert img.dtype != np.uint8
    mean = np.float64(np.array(mean).reshape(1, -1))
    stdinv = 1 / np.float64(np.array(std).reshape(1, -1))
    if to_rgb:
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)  # inplace
    cv2.subtract(img, mean, img)  # inplace
    cv2.multiply(img, stdinv, img)  # inplace
    return img
  
def preprocess_image(image_path, camera_roi, model_input_shape=[1024, 576]):
    """Do all types of image preprocessing here"""

    #print("image path: ", image_path)
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED).astype(np.float32) # was uint8
    #cropped_image = image[roi["top"]:roi["height"], roi["left"]:roi["width"], :]
    H, W = image.shape[:2]
    roi = parse_roi(W, H, **camera_roi)
    l, t, r, b = roi 
    cropped_image = image[t:b, l:r, :]
    resized_image = cv2.resize(
        cropped_image, tuple(model_input_shape), interpolation=cv2.INTER_LINEAR,
    )

    normalized_img = denormalize(
        resized_image,
        IMG_NORM_CFG["mean"],
        IMG_NORM_CFG["std"],
        IMG_NORM_CFG["to_rgb"],
    )

    # expanded_img = np.expand_dims(resized_image, 0)
    expanded_img = np.expand_dims(normalized_img, 0)
    transposed_img = np.transpose(expanded_img, (0, 3, 1, 2))    # (1, 288, 864, 3) -> (1, 3, 512, 864)
    preprocessed_img = np.ascontiguousarray(transposed_img)
    return preprocessed_img
  
def process_images(preprocessed_img, idx2keys, path_onnx="model_remove.onnx"):
    """Load CondLane Model and process images"""

    onnx_model = onnxruntime.InferenceSession(path_onnx)

    input_data = {"image": preprocessed_img}
    raw_model_output = onnx_model.run(None, input_data)
    
    model_output_dict = {}
    for k, v in idx2keys.items():
        model_output_dict.update({k: raw_model_output[v]})

    return model_output_dict

def cmp_to_key(mycmp):
    """Convert a cmp= function into a key= function"""

    class K(object):
        __slots__ = ["obj"]

        def __init__(self, obj):
            self.obj = obj

        def __lt__(self, other):
            return mycmp(self.obj, other.obj) < 0

        def __gt__(self, other):
            return mycmp(self.obj, other.obj) > 0

        def __eq__(self, other):
            return mycmp(self.obj, other.obj) == 0

        def __le__(self, other):
            return mycmp(self.obj, other.obj) <= 0

        def __ge__(self, other):
            return mycmp(self.obj, other.obj) >= 0

        __hash__ = None

    return K
  
def softmax(scores, axis=-1):
    exp = np.exp(scores - np.max(scores, axis, keepdims=True))
    p = exp / np.sum(exp, axis, keepdims=True)
    return p


def attr_group(attr, with_softmax=True):
    attr = np.split(attr, np.array([13, 19]))
    if with_softmax:
        attr = list(map(softmax, attr))
    return attr

def gather_row(row, x_i, kernel=3):
    W = row.shape[-1]
    values = [row[x_i]] * kernel
    for dx in range(1, 1 + int(kernel // 2)):
        if x_i + dx < W:
            values[+dx] = row[x_i + dx]
        if x_i - dx >= 0:
            values[-dx] = row[x_i - dx]
    return max(values)
  
def check_len(points, th_len, th_kps_min, th_kps_max):
    if len(points) < th_kps_min:
        return False
    else:
        if len(points) >= th_kps_max:
            return True
        else:
            line_len = np.linalg.norm(points[:-1] - points[1:], 2, -1).sum()
            return line_len >= th_len

def update_visit(visit, line, value=+1, th=2, repeat=1):
    H, W = visit.shape[-2:]
    L = len(line)

    def expand(ss, es):
        ss_ = []
        es_ = []
        for i, (start, stop) in enumerate(zip(ss, es)):
            if i > 0:
                start = min(start, ss[i - 1])
                stop = max(stop, es[i - 1])
            if i < L - 1:
                start = min(start, ss[i + 1])
                stop = max(stop, es[i + 1])
            ss_.append(start)
            es_.append(stop)
        return ss_, es_

    starts = [x - th for x, y in line]
    stops = [x + th for x, y in line]
    for _ in range(repeat):
        starts, stops = expand(starts, stops)
    for i, (x, y) in enumerate(line):
        y = int(y)
        if y < 0 or y >= H:
            continue
        start = starts[i]
        stop = stops[i]
        start = max(int(np.floor(start)), 0)
        stop = min(int(np.ceil(stop)), W - 1)
        visit[y, start : stop + 1] += value
        if i == 0 and y > 0:
            visit[y - 1, start : stop + 1] += value
        if i == L - 1 and y < H - 1:
            visit[y + 1, start : stop + 1] += value
    return visit

def field_pass_v4_simp(
        start,           #None
        start_point_pos, #start point
        proposal_type,   #START_PROPOSAL or MASK_PROPOSAL
        len_field,      # there is only roadside_length, no laneline_length, it means the the length of roadside, and scale it
        inv_len_field,  # inv_len_field always None
        vec_field,     #laneline field means the increment along laneline, roadside field means the increment along roadside
        inv_vec_field, #there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field, keep in mind that there two direction along the laneline
        attr_field, #attribute for lane type, lane color, and roadside type
        line_mask,  #segmentation results for laneline
        bk=None,    #alway None
        dp=None,     #use dp to decide whether to skip the start point proposal or not
        pc=0,       #pc=0 is laneline pc=1 is roadside
        kernel=3,
        img_name="",
):
    H, W = vec_field.shape[-2:] #vec_field.shape: (2, 2, 144, 256)
    W = int(W/2)
    num_row_point = W * 2

    weights = [1, 0.8, 0.6, 0.4, 0.2]
    idxs = []
    points = []
    line_pos = np.zeros(shape=[H], dtype=np.float32)
    line_vector_weight = np.zeros(shape=[H], dtype=np.float32)

    start_x, start_y = start_point_pos
    start_x_idx = int(np.clip(start_x * 2, 0, num_row_point - 1))
    start_y_idx = int(np.clip(start_y, 0, H - 1))

    points.append([start_x, start_y])
    if dp is not None:
        # the grid have been visited, skip it
        if dp[start_y_idx, start_x_idx] >= 1:
            return None, None
        idxs.append([start_x_idx, start_y_idx])

    mem_score = 1
    forward_go = True
    x_idx, y_idx = start_x_idx, start_y_idx

    while forward_go:
        forward_go = False
        ref_x = np.clip((x_idx + 0.5) / 2, 0, W - 1)

        # next position
        for j in range(vec_field.shape[0]):
            if y_idx - j - 1 >= 0:
                w = weights[j]
                dx = vec_field[j, y_idx, x_idx]
                if None is not None:
                    dx *= (W / None)
                line_pos[y_idx - j - 1] += (dx + ref_x) * w
                line_vector_weight[y_idx - j - 1] += w
        cur_y = y_idx - 1
        if cur_y < 0 or cur_y > H - 1:
            break
        cur_x = line_pos[y_idx - 1] / line_vector_weight[y_idx - 1]
        if cur_x < 0 or cur_x > W - 1:
            break
        x_idx = int(cur_x * 2)
        y_idx = int(cur_y)
        if x_idx < 0 or y_idx < 0 or x_idx > num_row_point - 1 or y_idx > H - 1:
            break
        if dp is not None:
            if dp[y_idx, x_idx] >= 1:
                break
            idxs.append([x_idx, y_idx])

        # next mask score (for both laneline and roadside)
        mask_score = line_mask[y_idx, int(x_idx / 2)]
        mem_score = 0.4 * mem_score + (1 - 0.4) * mask_score
        points.append([cur_x, cur_y])
        
        if 0 < y_idx < H - 1 and 0 < x_idx < num_row_point - 1:
            if mem_score >= 0.5:
                forward_go = True

    # Inverse direction for MASK_PROPOSAL (both laneline and roadside can use this)
    if proposal_type == "MASK_PROPOSAL" and inv_vec_field is not None:
        inv_idxs = idxs[::-1]
        inv_points = points[::-1]
        inv_go = True
        mem_score = 1
        x_idx, y_idx = start_x_idx, start_y_idx
        while inv_go:
            inv_go = False
            ref_x = np.clip((x_idx + 0.5) / 2, 0, W - 1)
            # next position
            for j in range(vec_field.shape[0]):
                if y_idx + j + 1 < H:
                    w = weights[j]
                    dx = inv_vec_field[j, y_idx, x_idx]
                    if None is not None:
                        dx *= (W / None)
                    line_pos[y_idx + j + 1] += (dx + ref_x) * w
                    line_vector_weight[y_idx + j + 1] += w
            cur_y = y_idx + 1
            if cur_y < 0 or cur_y > H - 1:
                break
            cur_x = line_pos[y_idx + 1] / line_vector_weight[y_idx + 1]
            if cur_x < 0 or cur_x > W - 1:
                break
            x_idx, y_idx = int(cur_x * 2), int(cur_y)
            if x_idx < 0 or y_idx < 0 or x_idx > num_row_point - 1 or y_idx > H - 1:
                break
            if dp is not None:
                if dp[y_idx, x_idx] >= 1:
                    break
                inv_idxs.append([x_idx, y_idx])

            # next mask score
            mask_score = line_mask[y_idx, int(x_idx / 2)]
            mem_score = 0.4 * mem_score + (1 - 0.4) * mask_score
            inv_points.append([cur_x, cur_y])
            if 0 < y_idx < H - 1 and 0 < x_idx < num_row_point - 1:
                if mem_score > 0.5:
                    inv_go = True

        points = inv_points[::-1]
        idxs = inv_idxs[::-1]
    
    points = np.array(points)
    points = points + [0, 0.5]
    kp_thr = 35 if pc == 0 else 35
    if not check_len(points, 10, 6, kp_thr):
        return None, None
    th_dp_radius = 2 if pc == 0 else 9
    update_visit(dp, idxs, 3, th_dp_radius, th_dp_radius)
    attr_scores = []
    for x_, y_ in points:
        x_ = int(x_ / 4)
        y_ = int(y_ / 4)
        if x_ < 0 or x_ >= attr_field.shape[2] or y_ >= attr_field.shape[1]:
            continue
        attr_scores.append(attr_field[:, y_, x_])
    return points, attr_scores
  
def field_pass_v4_simp_old(
        start,           #None
        start_point_pos, #start point
        proposal_type,   #START_PROPOSAL or MASK_PROPOSAL
        len_field,      # there is only roadside_length, no laneline_length, it means the the length of roadside, and scale it
        inv_len_field,  # inv_len_field always None
        vec_field,     #laneline field means the increment along laneline, roadside field means the increment along roadside
        inv_vec_field, #there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field, keep in mind that there two direction along the laneline
        attr_field, #attribute for lane type, lane color, and roadside type
        line_mask,  #segmentation results for laneline
        bk=None,    #alway None
        dp=None,     #use dp to decide whether to skip the start point proposal or not
        pc=0,       #pc=0 is laneline pc=1 is roadside
        kernel=3,
        img_name="",
):
    H, W = vec_field.shape[-2:] #vec_field.shape: (2, 2, 144, 256)
    W = int(W/2)
    num_row_point = W * 2
    # for vec_field and inv_vec_field: (2, 2, 144, 256)→(2, 144, 256, 2)→(2, 144, 512)
    #vec_field = vec_field.reshape(-1, 2, H, W).transpose(0, 2, 3, 1).reshape(-1, H, num_row_point)
    
    #if inv_vec_field is not None:
    #    inv_vec_field = inv_vec_field.reshape(-1, 2, H, W).transpose(0, 2, 3, 1).reshape(-1, H, num_row_point)
        

    weights = [1, 0.8, 0.6, 0.4, 0.2]
    idxs = []
    points = []
    line_pos = np.zeros(shape=[H], dtype=np.float32)
    line_vector_weight = np.zeros(shape=[H], dtype=np.float32)

    start_x, start_y = start_point_pos
    start_x_idx = int(np.clip(start_x * 2, 0, num_row_point - 1))
    start_y_idx = int(np.clip(start_y, 0, H - 1))

    points.append([start_x, start_y])  # todo(liuhao1): 为何不是idx，没有用超分？
    if dp is not None:
        # the grid have been visited, skip it
        if dp[start_y_idx, start_x_idx] >= 1:
            return None, None
        idxs.append([start_x_idx, start_y_idx])

    
    mem_length = H
    mem_score = 1
    forward_go = True
    x_idx, y_idx = start_x_idx, start_y_idx

    if pc == 1:  # roadside debugging
        print(f"Debug roadside traversal - starting at x_idx={x_idx}, y_idx={y_idx}")
        print(f"Debug roadside traversal - start_x={start_x}, start_y={start_y}")
    
    iteration_count = 0

    while forward_go:
        forward_go = False
        ref_x = np.clip((x_idx + 0.5) / 2, 0, W - 1)

        # length (only for roadside)
        if len_field is not None:
            mem_length -= 1
            cur_len = len_field[y_idx, int(ref_x)]
            if cur_len < 2:
                cur_len = gather_row(len_field[y_idx], int(ref_x), kernel)
            if mem_length == H - 4:  # todo(liuhao1): why 4?
                mem_length = cur_len
            elif mem_length < H - 4:
                mem_length = 0.4 * mem_length + (1 - 0.4) * cur_len
            if pc == 1:
                print(f"Debug roadside - iteration {iteration_count}: mem_length={mem_length}, cur_len={cur_len}")
        else:
            mem_length = 0
            cur_len = 0

        # next position
        for j in range(vec_field.shape[0]):
            if y_idx - j - 1 >= 0:
                w = weights[j]
                dx = vec_field[j, y_idx, x_idx]
                if None is not None:
                    dx *= (W / None)
                line_pos[y_idx - j - 1] += (dx + ref_x) * w
                line_vector_weight[y_idx - j - 1] += w
        cur_y = y_idx - 1
        if cur_y < 0 or cur_y > H - 1:
            if pc == 1:
                print(f"Debug roadside traversal - stopping: cur_y={cur_y} out of bounds")
            break
        cur_x = line_pos[y_idx - 1] / line_vector_weight[y_idx - 1]
        if cur_x < 0 or cur_x > W - 1:
            if pc == 1:
                print(f"Debug roadside traversal - stopping: cur_x={cur_x} out of bounds")
            break
        x_idx = int(cur_x * 2)
        y_idx = int(cur_y)
        if x_idx < 0 or y_idx < 0 or x_idx > num_row_point - 1 or y_idx > H - 1:
            if pc == 1:
                print(f"Debug roadside traversal - stopping: indices out of bounds x_idx={x_idx}, y_idx={y_idx}")
            break
        if dp is not None:
            if dp[y_idx, x_idx] >= 1:
                if pc == 1:
                    print(f"Debug roadside traversal - stopping: dp already visited")
                break
            idxs.append([x_idx, y_idx])

        # next mask score (only for laneline)
        if pc == 0:
            mask_score = line_mask[  # todo(liuhao1): mask map also super resolution
                y_idx,
                int(x_idx / 2)]
            mem_score = 0.4 * mem_score + (1 - 0.4) * mask_score
        else:
            mem_score = 0
        points.append([cur_x, cur_y])
        if 0 < y_idx < H - 1 and 0 < x_idx < num_row_point - 1:
            if (pc == 1 and mem_length >= 2 and cur_len >= 2) or (pc == 0 and mem_score >= 0.5):
                forward_go = True

    if pc == 0 and proposal_type == "MASK_PROPOSAL" and inv_vec_field is not None:
        inv_idxs = idxs[::-1]
        inv_points = points[::-1]
        inv_go = True
        mem_score = 1
        x_idx, y_idx = start_x_idx, start_y_idx
        while inv_go:  # length >= 1.0 and y_idx < H - 1 and 0 <= x_idx < num_row_point:
            inv_go = False
            ref_x = np.clip((x_idx + 0.5) / 2, 0, W - 1)
            # next position
            for j in range(vec_field.shape[0]):  # todo(liuhao1): inv_vec_field
                if y_idx + j + 1 < H:
                    w = weights[j]
                    dx = inv_vec_field[j, y_idx, x_idx]
                    if None is not None:
                        dx *= (W / None)
                    line_pos[y_idx + j + 1] += (dx + ref_x) * w
                    line_vector_weight[y_idx + j + 1] += w
            cur_y = y_idx + 1
            if cur_y < 0 or cur_y > H -1:
                break
            cur_x = line_pos[y_idx + 1] / line_vector_weight[y_idx + 1]
            if cur_x < 0 or cur_x > W - 1:
                if pc == 1:
                    print(f"Debug roadside traversal - stopping: cur_x={cur_x} out of bounds")
                    break
            x_idx, y_idx = int(cur_x * 2), int(cur_y)
            if x_idx < 0 or y_idx < 0 or x_idx > num_row_point - 1 or y_idx > H - 1:
                print(f"Debug roadside traversal - stopping: indices out of bounds x_idx={x_idx}, y_idx={y_idx}")
                break
            if dp is not None:
                if dp[y_idx, x_idx] >= 1:
                    break
                inv_idxs.append([x_idx, y_idx])

            # next mask score
            mask_score = line_mask[
                y_idx,
                int(x_idx / 2)]
            mem_score = 0.4 * mem_score + (1 - 0.4) * mask_score
            inv_points.append([cur_x, cur_y])
            if 0 < y_idx < H - 1 and 0 < x_idx < num_row_point - 1:
                if mem_score > 0.5:
                    inv_go = True

        points = inv_points[::-1]
        idxs = inv_idxs[::-1]
    
    
    points = np.array(points)
    points = points + [0, 0.5]
    kp_thr = 35 if pc == 0 else 35
    if not check_len(points, 10, 6, kp_thr):
        return None, None
    th_dp_radius = 2 if pc == 0 else 9
    # update_overlap(dp, idxs, r=th_dp_radius)
    update_visit(dp, idxs, 3, th_dp_radius, th_dp_radius)
    attr_scores = []
    for x_, y_ in points:
        x_ = int(x_ / 4)
        y_ = int(y_ / 4)
        if x_ < 0 or x_ >= attr_field.shape[2] or y_ >= attr_field.shape[1]:
            continue
        attr_scores.append(attr_field[:, y_, x_])
    return points, attr_scores
########################################################  
  
def find_hot_points(heat_map, threshold=0.6):
    """Finds the location of hot points

    This function finds those points in a heat map which their value is higher than the threshold.
    """
    indexes = list(np.where(heat_map > threshold))
    points = (
        np.stack(indexes, -1),
        heat_map[indexes[0], indexes[1], indexes[2], indexes[3]],
    )
    return points
  
def process_v4_batch_size_2(
    proposal_indices,
    cls_score,
    output,
):
    lines = {}
    H, W = output["laneline_field"].shape[2:]
    # proposals from heatmap
    
    
    nms_proposal_indices = {}
    
    if proposal_indices is not None and True:
    #if proposal_indices is not None and self.with_hm:
        _, _, hm_h, hm_w = output["sigmoid_proposal_offset"].shape
        proposal_hm_ratio = H / hm_h
        for (pn, pc, ph, pw), s in zip(proposal_indices, cls_score): #pn is picture number, pc=0 for laneline, pc=1 for roadside, ph is y coordinate for start point proposal, pw is x coordinate for start point proposal
            off_x, off_y = output["sigmoid_proposal_offset"][pn, pc * 2:pc * 2 + 2, ph, pw]
            off_x, off_y = off_x * hm_w, off_y * hm_h #scale up to get the real offset
            start_x, start_y = np.clip(pw + 0.5 + off_x, 0, hm_w -1), np.clip(ph + 0.5 + off_y, 0, hm_h - 1) #compute start point coordinates for start points
            img_id = (pn, pc)
            if img_id not in nms_proposal_indices:
                nms_proposal_indices[img_id] = {}

            proposal = (int(start_x), int(start_y))
            if proposal not in nms_proposal_indices[img_id]:
                nms_proposal_indices[img_id][proposal] = (s, 1, [[      #s is the classification score whether the start point is laneline/roadside or not
                    start_x * proposal_hm_ratio,
                    start_y * proposal_hm_ratio     #scale up to get the real start point
                ]])
            else:
                score, cnt, start_points = nms_proposal_indices[img_id][
                    proposal]
                start_points.append([
                    start_x * proposal_hm_ratio,
                    start_y * proposal_hm_ratio
                ])
                nms_proposal_indices[img_id][proposal] = (score + s,
                                                            cnt + 1,
                                                            start_points)
    
    # proposals from mask only for lane
    mask_proposal_indices = {}
    for (pn, pc, ph, pw), s in zip(output["mask_pos_tensor"], #ph is y coordinate for start point proposal, pw is x coordinate for start point proposal
                                    output["mask_scores"]):
        if pc == 1: continue
        if ph >= H - 30: 
        #if ph >= H - self.mask_ignores: 
            continue 
        img_id = (pn, pc)       #pn is picture No.,pc=0 for laneline
        if img_id not in mask_proposal_indices:
            mask_proposal_indices[(pn, pc)] = [
                (s, 1, np.array([pw + 0.5, ph]), 'MASK_PROPOSAL')   #s is the classification score whether the start point is laneline or not
            ]
        else:
            mask_proposal_indices[(pn, pc)].append(
                (s, 1, np.array([pw + 0.5, ph]), 'MASK_PROPOSAL'))




    ordered_proposals_dict = {}
    for img_id in nms_proposal_indices:
        # img_id contains (img_idx, lane_type), so dp will be cleared when handling roadside and lane in single image
        ordered_proposals = [
            nms_proposal_indices[img_id][k]
            for k in nms_proposal_indices[img_id]
        ]
        ordered_proposals = sorted(
            [(v[0], v[1], np.array(v[2]).mean(axis=0), 'START_PROPOSAL')
                for v in ordered_proposals],
            key=cmp_to_key(lambda a, b: -a[0] * a[2][1] + b[0] * b[2][1]))   #sort lane and roadside start points proposal by specific rule
        ordered_proposals_dict[img_id] = ordered_proposals
        
    for img_id in mask_proposal_indices:
        mask_proposals = mask_proposal_indices[img_id]
        mask_ordered_proposals = sorted(
            mask_proposals,
            key=cmp_to_key(lambda a, b: -a[0] * a[2][1] + b[0] * b[2][1]))  #sort lane start points proposal by specific rule
        ordered_proposals_dict[img_id] = ordered_proposals_dict.get( img_id, []) + mask_ordered_proposals   #add and merge lane start points proposal 


    #print("ordered_proposals_dict: ", ordered_proposals_dict.keys())    
    for img_id, ordered_proposals in ordered_proposals_dict.items():    #walk through the total lane and roadside start points
        pn, pc = img_id                 
        #print("pn: ", pn)#pn is picture number, pc=0 for laneline, pc=1 for roadside,
        dp = np.zeros(
            shape=(H, W * 2), dtype=np.float32) 
        for k, proposal in enumerate(ordered_proposals):
            if proposal[-1] == "MASK_PROPOSAL":
                #fastly filter mask proposal
                x, y = proposal[2]
                #x, y = int(x * self.num_row_ref_point), int(y)
                x, y = int(x * 2), int(y)

                if dp[y, x] > 0: continue       #dp is used to skip some laneline start point proposal 
            s, cnt, start_point_pos, proposal_type = proposal
            
            if pc == 0:
                start = None
                bk = None
                len_field =  None #for output, there is only roadside_length, not laneline_length, it means the the length of roadside
                inv_len_field =  None #for output, there is not roadside_length, not laneline_length, so it's always None
                #vec_field = output[5][pn]  #for output, laneline field means the increment along laneline, roadside field means the increment along roadside
                vec_field = output["laneline_vec_field"][pn]
                #inv_vec_field = output[9][pn]   #for output, there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field
                inv_vec_field = output["field_pass_simp_laneline_inv_vector_field"][pn]
                points, attr_scores = field_pass_v4_simp(
                    start, #None
                    start_point_pos, #start point
                    proposal_type, #START_PROPOSAL or MASK_PROPOSAL
                    len_field=None, # there is only roadside_length, no laneline_length, it means the the length of roadside, and scale it
                    inv_len_field=None,  # inv_len_field always None
                    vec_field=vec_field,   #laneline field means the increment along laneline, roadside field means the increment along roadside
                    inv_vec_field=inv_vec_field, #there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field, keep in mind that there two direction along the laneline
                    attr_field=output["attributes"][pn], #for lane type, lane color, and roadside type
                    line_mask=output["sigmoid_line_mask"][pn][pc], #segmentation results for laneline
                    bk=bk, #always None
                    dp=dp if dp is not None else None,
                    pc=pc, #pc=0 is laneline pc=1 is roadside
                )
            else: 
                start = None
                bk = None
                #len_field = output[7][pn][0] #for output, there is only roadside_length, not laneline_length, it means the the length of roadside
                len_field = output["scale_length_roadside_length"][pn][0]
                inv_len_field =  None #for output, there is not roadside_length, not laneline_length, so it's always None
                #vec_field = output[6][pn]  #for output, laneline field means the increment along laneline, roadside field means the increment along roadside
                vec_field = output["roadside_vec_field"][pn]
                inv_vec_field = None  #for output, there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field
                points, attr_scores = field_pass_v4_simp(
                    start, #None
                    start_point_pos, #start point
                    proposal_type, #START_PROPOSAL or MASK_PROPOSAL
                    #len_field=scale_length(len_field), # there is only roadside_length, no laneline_length, it means the the length of roadside, and scale it
                    len_field = len_field,
                    inv_len_field=None,  # inv_len_field always None
                    vec_field=vec_field,   #laneline field means the increment along laneline, roadside field means the increment along roadside
                    inv_vec_field=inv_vec_field, #there is only laneline_inv_vector_field, which also means the increment along laneline, and there is no roadside_inv_vector_field, keep in mind that there two direction along the laneline
                    attr_field=output["attributes"][pn], #for lane type, lane color, and roadside type
                    line_mask=output["sigmoid_line_mask"][pn][pc], #segmentation results for laneline
                    bk=bk, #always None
                    dp=dp if dp is not None else None,
                    pc=pc, #pc=0 is laneline pc=1 is roadside
                )
            
        

            lane = dict(
                image_id=pn,
                label_id=pc,
                confidence=float(s),
                proposal=list(proposal),
                key_points=[],
                attribute=[],
            )
            if points is not None:
                attr_scores = np.stack(attr_scores).mean(0)
                lane.update({
                    "key_points": points,
                    "attribute": attr_group(attr_scores),
                })
            if (pn, pc) not in lines:
                lines[(pn, pc)] = []
            lines[(pn, pc)].append(lane)
    nms_lines = []
    for k in lines:
        nms_lines.extend(lines[k])
    return nms_lines
  
def softmax(scores, axis=-1):
    exp = np.exp(scores - np.max(scores, axis, keepdims=True))
    p = exp / np.sum(exp, axis, keepdims=True)
    return p

def attr_group(attr, with_softmax=True):
    attr = np.split(attr, np.array([13, 19]))
    if with_softmax:
        attr = list(map(softmax, attr))
    return attr

def fmt_pts(pts, roi=None):
    if roi is not None:
        l = roi["left"]
        t = roi["top"]
        r = l + roi["width"]
        b = t + roi["height"]
        points = [
            dict(x=x, y=y) for x, y in pts if l <= x <= r and t <= y <= b
        ]
    else:
        points = [dict(x=x, y=y) for x, y in pts]
    return {
        "$kesonType": "array",
        "points": points,
    }

def fmt_attr(attr, flag):
    assert flag in ['lane', 'side']
    if len(attr) <= 0:
        return {}
    ret = {}
    for idx, cate in enumerate(['lane_type', 'lane_color', 'roadside']):
        if flag in cate:
            ret[cate] = dict(zip({'lane_type': ['NO_LANE', 'LANE_MARKING'], 
                                'lane_color': ['NO_LANE', 'WHITE'], 
                                'roadside': ['NO_SIDE', 'ROADSIDE']}[cate], attr[idx].tolist()))
    return ret

def fmt_proposals(proposal=[]):
    if len(proposal) <= 0:
        return proposal
    return [
        float(proposal[0]), proposal[1], proposal[2].tolist(), proposal[3]
    ],

def fix_points(lanes, roi, w, h, scale=1, off=True):
    ratio = [scale * roi["width"] / w, scale * roi["height"] / h]
    off = [roi["left"], roi["top"]] if off else 0

    def fn(points):
        if len(points) <= 0:
            return []
        return points * ratio + off

    for key in range(len(lanes)):
        if isinstance(lanes[key], dict):
            lanes[key]["key_points"] = fn(lanes[key]["key_points"])
            if "break_points" in lanes[key]:
                lanes[key]["break_points"] = fn(lanes[key]["break_points"])
            if "proposal" in lanes[key]:
                lanes[key]["proposal"][2] = fn(lanes[key]["proposal"][2])
        else:
            lanes[key] = fn(lanes[key])
    return lanes

def fmt_pred(lanes, roi, w, h, label, downscale):
    lanes = fix_points(lanes, roi, w, h, downscale)
    if label == "laneline":
        preds = [
            dict(
                label="LANELINE",
                roi=roi,
                confidence=lanes[i]["confidence"],
                key_points=fmt_pts(lanes[i]["key_points"]),
                attribute=fmt_attr(lanes[i]["attribute"], "lane"),
                proposal=fmt_proposals(lanes[i].get("proposal", [])),
            ) for i in range(len(lanes))
        ]
    else:
        preds = [
            dict(
                label="ROADSIDE",
                roi=roi,
                confidence=lanes[i]["confidence"],
                key_points=fmt_pts(lanes[i]["key_points"]),
                attribute=fmt_attr(lanes[i]["attribute"], "side"),
                proposal=fmt_proposals(lanes[i].get("proposal", [])),
            ) for i in range(len(lanes))
        ]
    return preds

def format_results(results, image_path, image_prefix):
    image_path = image_path.split("\\")[-1]
    results["pred"] = [results["pred"]]
    
    return {
        "image_path": image_path, #the image_path has to be in the format that it is in the ground_truth.txt file -> test/filename/<image_name>
        "img_prefix": image_prefix,
        "results": results["pred"]
    }

def write_results_to_file(results_list, out_dir):
    with open(os.path.join(out_dir, f"runner_result{yaml_content['img_scale'][0]}_{yaml_content['img_scale'][1]}.txt"), "w") as f:
        for result in results_list:
            for res in result["results"]:
                for item in res:
                    item["image_path"] = result["image_path"]
                    item["img_prefix"] = result["img_prefix"]
                    f.write(json.dumps(item) + "\n")
                    
def write_raw_results_to_file(results_list, output_file_path):
    """
    Save the raw_outputs list to a text file, each raw_output as a JSON string.

    Args:
        results_list (list): List of dictionaries containing model outputs.
        output_file_path (str): Path to the output text file.
    """
    def convert_ndarray(obj):
        """
        Helper function to convert numpy arrays to lists for JSON serialization.
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")
    
    with open(output_file_path, 'w') as file:
        for output in results_list:
            # Serialize the dictionary with ndarray conversion
            file.write(json.dumps(output, default=convert_ndarray) + '\n')
                
def parse_result(result_files, single_picture):
    if isinstance(result_files, str):
        result_files = [result_files]
    data = {}
    image_path = single_picture
    for res_file in result_files:
        data[image_path] = []
        for line in open(res_file):
            line = json.loads(line)
            #image_path = single_picture
            data.setdefault(image_path, [])
            data[image_path].append(line)

    return data

  
if __name__ == "__main__":
    yaml_content = get_yaml_config()

    idx2keys = {
        'laneline_field': 0,
        'attributes' : 1,
        'heat_nms_weight_by_relu6_proposal_heatmap': 22,
        'heat_nms_weight_by_relu6_line_mask': 23,
        'sigmoid_proposal_offset': 24,
        'sigmoid_line_mask': 25,
        'laneline_vec_field': 26,
        'roadside_vec_field': 27,
        'field_pass_simp_laneline_inv_vector_field': 28,
        'scale_length_roadside_length': 29
    }
    images_paths, image_prefixes = get_images_paths(yaml_content)
    accumulated_results = []
    raw_outputs = []
    for i, (image_path, image_prefix) in enumerate(zip(images_paths, image_prefixes)):  
        print(f"Working on image {i}: {image_path}")
        # yaml_content = get_yaml_config()
        # Preprocess image
        preprocessed_img = preprocess_image(
            image_path, 
            yaml_content["camera_roi"], 
            model_input_shape=yaml_content["img_scale"]
        )
        
        # Pass the image through the ONNX model
        start_model = time.perf_counter()
        model_output_dict = process_images(preprocessed_img, idx2keys, path_onnx=yaml_content["path_onnx"])
        end_model = time.perf_counter()
        
        time_taken_by_model = end_model - start_model
        
        proposal_indices, cls_score = find_hot_points(
            model_output_dict["heat_nms_weight_by_relu6_proposal_heatmap"]
        )
        
        mask_pos_tensor, mask_scores = find_hot_points(
            model_output_dict["heat_nms_weight_by_relu6_line_mask"]
        )

        model_output_dict["mask_pos_tensor"] = mask_pos_tensor
        model_output_dict["mask_scores"] = mask_scores
        
        predictions = process_v4_batch_size_2(proposal_indices, cls_score, model_output_dict)
        
        ret = []
        shape = (yaml_content["img_scale"][1], yaml_content["img_scale"][0], 3)
        scale = yaml_content["mask_downscale"]
        roi = {
            "top": yaml_content["actual_scale"][1] * yaml_content["camera_roi"]["t"], #change
            "left": yaml_content["actual_scale"][0] * yaml_content["camera_roi"]["l"],
            "width": yaml_content["actual_scale"][0] * (yaml_content["camera_roi"]["r"] - yaml_content["camera_roi"]["l"]),
            "height": yaml_content["actual_scale"][1] * (yaml_content["camera_roi"]["b"] - yaml_content["camera_roi"]["t"]),
            "#keson_code": "RCT"
        }
        ret.append(dict(gt=[], pred=[]))
        for j, label in enumerate(["laneline", "roadside"]):
            dts = [_ for _ in predictions if _["image_id"] == 0 and _["label_id"] == j]
            dts = fmt_pred(dts, roi, shape[1], shape[0], label, scale)
            ret[-1]["pred"].extend(dts)
        result = format_results(ret[0], image_path.split("/")[-1], image_prefix=image_prefix) #change
        accumulated_results.append(result)

    write_results_to_file(accumulated_results, "./eval_files")
    