import os
import glob
import numpy as np
import open3d as o3d
import json

img_names = ['Camera_8', 'Camera_9', 'Camera_10', 'Camera_11']
lid_names = ['innovusion_lidar_front', 'innovusion_lidar_front4', 'innovusion_lidar_front2', 'innovusion_lidar_front3']

extrinsics = {
    'Camera_8': np.array([[-0.0241561, 0.999466, 0.0219908, -0.604871],
                          [-0.99969,  -0.0240178, -0.00653237,  -0.0779449],
                          [ -0.00600074,  -0.0221418,  0.999736, 0.283145], 
                          [0, 0, 0, 1]]),
    'Camera_9': np.array([[-0.0549339,   0.934659,  -0.351272 ,  0.650412],
                          [-0.995492, -0.0785105, -0.0532186 ,  -1.19887],
                          [-0.0773199,   0.346766,    0.93476 ,   1.00866],
                          [0, 0, 0, 1]]),
    'Camera_10': np.array([[0.00742267,    0.999972 ,-0.00132157  ,0.00411712],
                           [-0.999322,  0.00746545  ,  0.036065,   -0.166229],
                           [0.0360738 , 0.00105299 ,   0.999348  ,   0.10421], 
                           [0, 0, 0, 1]]),
    'Camera_11': np.array([[0.015703,  0.932397,  0.361094, -0.661901], 
                           [-0.999816, 0.0106474 ,0.0159866, -0.976179],
                           [0.0110611, -0.361278,  0.932393,  0.871379], 
                           [0, 0, 0, 1]]),
}

# Load the PCD file and JSON with 3D bounding boxes
def load_pcd_and_json(pcd_path, json_path):

    pcd = o3d.io.read_point_cloud(pcd_path)
    pcd.paint_uniform_color([0, 1, 1])  
    with open(json_path, 'r') as f:
        annotations = json.load(f)

    return pcd, annotations

# Function to convert quaternion to yaw angle (rotation around z-axis)
def quaternion_to_angle(quaternion):
    a, b, c, d = quaternion
    m = np.array([[1-2*(c*c+d*d),2*b*c-2*a*d,2*a*c+2*b*d],
                  [2*b*c+2*a*d,1-2*(b*b+d*d),2*c*d-2*a*b],
                  [2*b*d-2*a*c,2*a*b+2*c*d,1-2*(b*b+c*c)]],dtype=np.float32)
    d = np.clip
    e = m.reshape(-1)
    a = e[0]
    f = e[1]
    g = e[2]
    h = e[3]
    k = e[4]
    l = e[5]
    m = e[6]
    n = e[7]
    e = e[8]
    y = np.arcsin(d(g, -1, 1))
    if 0.99999 > np.abs(g):
        x = np.arctan2( - l, e)
        z = np.arctan2( - f, a)
    else:
        x = np.arctan2(n, k)
        z = 0
    roll = x
    pitch = y
    yaw = z
    return roll, pitch, yaw

def angle2r(euler_angle: list, order="xyz") -> np.array:
    if euler_angle is None:
        return None
    b = np.zeros(9)
    c = euler_angle[0]
    d = euler_angle[1]
    e = euler_angle[2]
    f = np.cos(c)
    c = np.sin(c)
    g = np.cos(d)
    d = np.sin(d)
    h = np.cos(e)
    e = np.sin(e)
    order = order.upper()
    if "XYZ" == order:
        a = f * h
        k = f * e
        l = c * h
        m = c * e
        b[0] = g * h
        b[1] = -g * e
        b[2] = d
        b[3] = k + l * d
        b[4] = a - m * d
        b[5] = -c * g
        b[6] = m - a * d
        b[7] = l + k * d
        b[8] = f * g
    elif "YXZ" == order:
        a = g * h
        k = g * e
        l = d * h
        m = d * e
        b[0] = a + m * c
        b[1] = l * c - k
        b[2] = f * d
        b[3] = f * e
        b[4] = f * h
        b[5] = -c
        b[6] = k * c - l
        b[7] = m + a * c
        b[8] = f * g
    elif "ZXY" == order:
        a = g * h
        k = g * e
        l = d * h
        m = d * e
        b[0] = a - m * c
        b[1] = -f * e
        b[2] = l + k * c
        b[3] = k + l * c
        b[4] = f * h
        b[5] = m - a * c
        b[6] = -f * d
        b[7] = c
        b[8] = f * g
    elif "ZYX" == order:
        a = f * h
        k = f * e
        l = c * h
        m = c * e
        b[0] = g * h
        b[1] = l * d - k
        b[2] = a * d + m
        b[3] = g * e
        b[4] = m * d + a
        b[5] = k * d - l
        b[6] = -d
        b[7] = c * g
        b[8] = f * g
    elif "YZX" == order:
        z = np.arcsin(d(g, -1, 1))
        if 0.99999 > np.abs(g):
            x = np.arctan2(-l, e)
            y = np.arctan2(-m, a)
        else:
            x = 0
            y = np.arctan2(h, k)
        return np.array([x, y, z], dtype=np.float32)
    elif "XZY" == order:
        z = np.arcsin(-d(f, -1, 1))
        if 0.99999 > np.abs(f):
            x = np.arctan2(n, k)
            y = np.arctan2(g, a)
        else:
            x = np.arctan2(-l, e)
            y = 0
    else:
        print("Not support the order", order)
        return None
    R = b.reshape(3, 3)
    return R

def compute_rotation_matrix(corners):
    center = np.mean(corners, axis=0)
    front_bottom_left = np.array(corners[0]) - center
    front_bottom_right = np.array(corners[1]) - center
    front_top_left = np.array(corners[2]) - center
    x_axis = front_bottom_right - front_bottom_left
    y_axis = front_bottom_left - front_top_left
    z_axis = np.cross(x_axis, y_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis /= np.linalg.norm(z_axis)
    rotation_matrix = np.column_stack((x_axis, y_axis, z_axis))
    return rotation_matrix

def compute_extent(corners):
    center = np.mean(corners, axis=0)
    x_extent = np.linalg.norm(corners[0] - corners[1])
    y_extent = np.linalg.norm(corners[0] - corners[2])
    z_extent = np.linalg.norm(corners[0] - corners[4])
    return center, [x_extent, y_extent, z_extent]

def anno2corners(coordinate, size, angles):
    cx, cy, cz = np.array(coordinate)
    extent = np.array([size[1], size[0], size[2]])
    rotation_matrix = angle2r(angles)
    l2, w2, h2 = extent / 2
    vertices = np.array([
        [-l2, -w2, -h2], [l2, -w2, -h2], [-l2, -w2, h2], [l2, -w2, h2],
        [-l2, w2, -h2], [l2, w2, -h2], [-l2, w2, h2], [l2, w2, h2]
    ])
    vertices_rotate = vertices @ rotation_matrix.T
    vertices_translated = vertices_rotate + [cx, cy, cz]
    return vertices_translated

def create_bbox_from_annotation(coordinate, size, angles, category):
    center = np.array(coordinate)
    extent = np.array([size[1], size[0], size[2]])
    rotation_matrix = angle2r(angles)
    bbox = o3d.geometry.OrientedBoundingBox(center, rotation_matrix, extent)
    if category.split(".")[0] == "Pedestrian":
        bbox.color = (1, 0, 0)
    elif category.split(".")[0] == "Cyclist":
        bbox.color = (0, 1, 0)
    elif category.split(".")[0] == "Vehicle":
        bbox.color = (0, 0, 1)
    else:
        bbox.color = (0.5, 0, 0.5)
    return bbox

def trans_cloud(pts_3d, trans_mat):
    pts_3d_hom = np.hstack((pts_3d, np.ones((pts_3d.shape[0], 1))))
    pts_3d_proj = np.transpose(np.dot(trans_mat, np.transpose(pts_3d_hom)))
    return pts_3d_proj[:, 0:3]

def r2yaw(r):
    r = r.reshape(-1)
    angle_y_cos = r[0]
    angle_y_sin = r[2]
    if angle_y_sin < 0:
        angle_y = -np.arccos(angle_y_cos)
    else:
        angle_y = np.arccos(angle_y_cos)
    return angle_y

def find_file_pairs(base_path):
    file_pairs = []
    for root, _, files in os.walk(base_path):
        pcd_files = {os.path.splitext(f)[0]: f for f in files if f.endswith('.pcd')}
        json_files = {os.path.splitext(f)[0]: f for f in files if f.endswith('.json')}
        common_keys = pcd_files.keys() & json_files.keys()
        for key in common_keys:
            file_pairs.append((os.path.join(root, pcd_files[key]), os.path.join(root, json_files[key])))
    return file_pairs

def main(pcd_path, json_path, output_path, extrinsic):
    trans_mat = extrinsic
    pcd, annotations = load_pcd_and_json(pcd_path, json_path)

    points_raw = np.array(pcd.points)
    points_new = trans_cloud(points_raw, trans_mat)
    save_name = os.path.join(output_path, os.path.basename(pcd_path))
    pcd_new = o3d.geometry.PointCloud()
    pcd_new.points = o3d.utility.Vector3dVector(points_new)
    o3d.io.write_point_cloud(save_name, pcd_new)

    anno_save_name = save_name.replace('.pcd', '.json')
    with open(anno_save_name, 'w') as f:
        annotations_new = []
        for anno in annotations["annos"]:
            coordinate = anno["coordinate"]
            size = anno["size"]
            angles = anno["rotation"]
            bbox = create_bbox_from_annotation(coordinate, size, angles, anno["category"])

            corner_points_raw = anno2corners(coordinate, size, angles)
            corner_points_new = trans_cloud(corner_points_raw, trans_mat)
            r_new = compute_rotation_matrix(corner_points_new)
            center_new, extent_new = compute_extent(corner_points_new)
            angle_new = [0, r2yaw(r_new), 0]

            anno["coordinate"] = [str(x) for x in center_new]
            anno["size"] = [str(x) for x in extent_new]
            anno["rotation"] = [str(x) for x in angle_new]
            annotations_new.append(anno)

        json.dump(annotations_new, f, indent=2)

if __name__ == "__main__":
    base_path = "/data8t_1/anas/6k Data"
    output_path = "/data8t_1/anas/6k_Data_Converted"
    os.makedirs(output_path, exist_ok=True)

    file_pairs = find_file_pairs(base_path)
    for pcd_path, json_path in file_pairs:
        print(f"Processing: {pcd_path} and {json_path}")
        b_name, v_name, name, _, lname, _ = os.path.basename(pcd_path).split('.')
        lid_id = lid_names.index(name)
        extrinsic = extrinsics[img_names[lid_id]]
        main(pcd_path, json_path, output_path, extrinsic)
