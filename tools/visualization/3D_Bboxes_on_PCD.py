import open3d as o3d
import numpy as np
import json
import math

def load_pcd_and_json(pcd_path, json_path):

    pcd = o3d.io.read_point_cloud(pcd_path)
    pcd.paint_uniform_color([0, 1, 1])  

    with open(json_path, "r") as f:
        annotations = json.load(f)

    return pcd, annotations

# Function to convert quaternion to yaw angle (rotation around z-axis)
def quaternion_to_angle(quaternion):
    # w,x,y,z = quaternion
    a, b, c, d = quaternion
    m = np.array(
        [
            [1 - 2 * (c * c + d * d), 2 * b * c - 2 * a * d, 2 * a * c + 2 * b * d],
            [2 * b * c + 2 * a * d, 1 - 2 * (b * b + d * d), 2 * c * d - 2 * a * b],
            [2 * b * d - 2 * a * c, 2 * a * b + 2 * c * d, 1 - 2 * (b * b + c * c)],
        ],
        dtype=np.float32,
    )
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
        x = np.arctan2(-l, e)
        z = np.arctan2(-f, a)
    else:
        x = np.arctan2(n, k)
        z = 0
    # Calculate yaw angle from quaternion
    roll = x
    pitch = y
    yaw = z
    return roll, pitch, yaw


# Create a 3D bounding box from size, position, and yaw rotation angle
def create_bbox_from_annotation(coordinate, size, angles, category):
    center = np.array(coordinate)
    # extent = np.array([size[1], size[0], size[2]])
    extent = np.array([size[0], size[1], size[2]])
    rotation_matrix = angle2r(angles)
    bbox = o3d.geometry.OrientedBoundingBox(center, rotation_matrix, extent)
    if category.split(".")[0] == "Pedestrian":
        bbox.color = (1, 0, 0)  # Red
    elif category.split(".")[0] == "Cyclist":
        bbox.color = (0, 1, 0)  # green
    elif category.split(".")[0] == "Vehicle":
        bbox.color = (0, 0, 1)  # Red
    else:
        bbox.color = (0.5, 0, 0.5)
    return bbox

def creat_arrow(center,angles):
    rotation_matrix = angle2r(angles) 
    
    arrow = o3d.geometry.TriangleMesh.create_arrow(cone_height=0.5,cone_radius=0.2,cylinder_height=1,cylinder_radius = 0.1)
    arrow.rotate(rotation_matrix,center=np.array([0, 0, 0]))
    arrow.translate(center)
    # arrow.paint_uniform_color([1, 0, 1])  # Blue for Z axis

    return arrow

def angle2r(euler_angle: list, order="xyz") -> np.array:
    """
    欧拉角传参（角度需要为弧度）
    :param theta:
    :return:
    """
    # euler_angle = checkEuler(euler_angle)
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
        a = f * g
        k = f * d
        l = c * g
        m = c * d
        b[0] = g * h
        b[1] = m - a * e
        b[2] = l * e + k
        b[3] = e
        b[4] = f * h
        b[5] = -c * h
        b[6] = -d * h
        b[7] = k * e + l
        b[8] = a - m * e
    elif "XZY" == order:
        a = f * g
        k = f * d
        l = c * g
        m = c * d
        b[0] = g * h
        b[1] = -e
        b[2] = d * h
        b[3] = a * e + m
        b[4] = f * h
        b[5] = k * e - l
        b[6] = l * e - k
        b[7] = c * h
        b[8] = m * e + a
    else:
        print("Not support the order", order)
        return None
    R = b.reshape(3, 3)
    return R    


def main(pcd_path):

    json_path = pcd_path[:-4] + ".json"
    pcd, annotations = load_pcd_and_json(pcd_path, json_path)

    bounding_boxes = []
    arrows = []
    try: 
        annos = annotations["annos"]
    except:
        annos = annotations
    for anno in annos:
        coordinate = anno["coordinate"]
        size = anno["size"]
        angles = anno["rotation"]
        coordinate = [float(x) for x in coordinate]
        size = [float(x) for x in size]
        angles = [float(x) for x in angles]
        # angles = quaternion_to_angle(quaternion)
        # angles = [0,angles[2],0]

        bbox = create_bbox_from_annotation(coordinate, size, angles, anno["category"])
        arrow = creat_arrow(center=coordinate,angles=angles)
        bounding_boxes.append(bbox)
        arrows.append(arrow)

    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0])  
    opt.point_size = 2 

    vis.add_geometry(pcd)
    for bbox in bounding_boxes:
        corner_points_pcd =  o3d.geometry.PointCloud()
        corner_points_pcd.points = bbox.get_box_points()
        vis.add_geometry(bbox)

        point = np.array(corner_points_pcd.points)[0,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([1, 0, 0])  # Color the sphere red
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[1,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([0, 1, 0])  # Color the sphere green
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[2,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([1, 1, 0])  # Color the sphere yellow
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[3,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([1, 0, 1])  # Color the sphere purple
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[4,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([0, 1, 1])  # Color the sphere 青色
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[5,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([0,0.5,1])  # Color the sphere  blue
        vis.add_geometry(sphere)
        point = np.array(corner_points_pcd.points)[6,:]
        sphere = o3d.geometry.TriangleMesh.create_sphere(0.05)
        sphere.translate(point)
        sphere.paint_uniform_color([1,1,1])  # Color the sphere  white
        vis.add_geometry(sphere)
        
    
    for arrow in arrows:
        vis.add_geometry(arrow)

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    import glob
    # path = '/home/linali/Downloads/FCOS3D_subsets/batch1_14355_done/14355/Test-095-20240806-0950'
    path = '/home/linali/Downloads/FCOS3D_subsets/batch1_14355_done/14355/Test-095-20240806-0950_trans_lidar2cam'
    pcds = glob.glob(path + "/*.pcd")
    for pcd in pcds:
        print(pcd)
        main(pcd)
