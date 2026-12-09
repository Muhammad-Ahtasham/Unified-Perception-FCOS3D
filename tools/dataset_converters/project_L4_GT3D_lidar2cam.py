import numpy as np
import glob, os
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
def quaternion_to_angle(quaternion): #check again!
    # w,x,y,z = quaternion
    a,b,c,d = quaternion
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
    # Calculate yaw angle from quaternion
    roll = x
    pitch = y
    yaw = z
    return roll,pitch,yaw

def r2angle(m, order='xyz') -> list:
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
        order = order.upper()
        if "XYZ" == order:
            y = np.arcsin(d(g, -1, 1))
            if 0.99999 > np.abs(g):
                x = np.arctan2( - l, e)
                z = np.arctan2( - f, a)
            else:
                x = np.arctan2(n, k)
                z = 0
        elif "YXZ" == order:
            x = np.arcsin(- d(l, -1, 1))
            if 0.99999 > np.abs(l):
                y = np.arctan2(g, e)
                z = np.arctan2(h, k)
            else:
                y = np.arctan2( - m, a)
                z = 0
        elif "ZXY" ==order:
            x = np.arcsin(d(n, -1, 1))
            if 0.99999 > np.abs(n):
                y = np.arctan2( - m, e)
                z = np.arctan2( - f, k)
            else:
                y = 0
                z = np.arctan2(h, a)
        elif "ZYX" ==order:
            y = np.arcsin( - d(m, -1, 1))
            if 0.99999 > np.abs(m):
                x = np.arctan2(n, e)
                z = np.arctan2(h, a)
            else:
                x = 0
                z = np.arctan2( - f, k)
        elif "YZX" ==order:
            z = np.arcsin(d(h, -1, 1))
            if 0.99999 > np.abs(h):
                x = np.arctan2( - l, k)
                y = np.arctan2( - m, a)
            else:
                x = 0
                y = np.arctan2(g, e)
        elif "XZY" ==order:
            z = np.arcsin( - d(f, -1, 1))
            if 0.99999 > np.abs(f):
                x = np.arctan2(n, k)
                y = np.arctan2(g, a)
            else:
                x = np.arctan2( - l, e)
                y = 0
        else:
            print("not support order",order)
            return None
        return np.array([x,y,z], dtype=np.float32)
def r2yaw(r):
    r = r.reshape(-1)
    angle_y  = np.arccos(r[0])
    angle_y_copy = np.arcsin(r[2])
    # print(angle_y,angle_y_copy)
    return angle_y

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


# Create a 3D bounding box from position, size and rotation angles
def create_bbox_from_annotation(coordinate, size, angles, category):
    center = np.array(coordinate)
    extent = np.array([size[1], size[0], size[2]])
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


def trans_cloud(pts_3d, trans_mat):
	'''
		Input: cloud_points: nx3 data
	'''
	# if trans_mat.shape[0] == 3:
	# 	trans_mat = np.vstack((trans_mat, np.array(0., 0., 0., 1.)))
	pts_3d_hom = np.hstack((pts_3d, np.ones((pts_3d.shape[0], 1))))
	pts_3d_proj = np.transpose(np.dot(trans_mat, np.transpose(pts_3d_hom)))
	return pts_3d_proj[:, 0:3]

def compute_rotation_matrix(corners):
    """
    Given the 3D coordinates of the eight corner points of a cuboid,
    compute the rotation matrix for the orientation of the cuboid.
    
    corners: List of 8 (x, y, z) coordinates for the corners of the cuboid.
    The order of the points should be known.
    """
    # Assuming the corners are in a specific sequence. For example:
    # corners = [(x1, y1, z1), (x2, y2, z2), ..., (x8, y8, z8)]
    
    # Compute the center of the object (average of all 8 corners)
    center = np.mean(corners, axis=0)
    
    # Compute the vectors representing the "edges" of the cuboid
    # We assume we have a "front" and "back" face of the cuboid, and the other vectors
    # represent directions along the x, y, and z axes.
    
    # Vectors representing the directions of the cuboid from its center
    front_bottom_left = np.array(corners[2]) - center
    front_bottom_right = np.array(corners[0]) - center
    front_top_left = np.array(corners[5]) - center
    front_top_right = np.array(corners[3]) - center
    back_bottom_left = np.array(corners[7]) - center
    back_bottom_right = np.array(corners[1]) - center
    back_top_left = np.array(corners[4]) - center
    back_top_right = np.array(corners[6]) - center

    # Define the local "basis" (i.e., x, y, z axes of the object)
    # This assumes the cuboid is aligned with the world axes in some fashion
    x_axis = front_bottom_right - front_bottom_left
    y_axis = front_bottom_left -front_top_left
    z_axis = np.cross(x_axis, y_axis)  # Use cross product to define z-axis
    
    # Normalize the axes
    x_axis /= np.linalg.norm(x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis /= np.linalg.norm(z_axis)
    
    # Create the rotation matrix from these axes
    rotation_matrix = np.column_stack((x_axis, y_axis, z_axis))
    
    return rotation_matrix

def compute_extent(corners):
    center = np.mean(corners, axis=0)
    x_extent = np.linalg.norm(corners[0] - corners[2])
    y_extent = np.linalg.norm(corners[0] - corners[3])
    z_extent = np.linalg.norm(corners[0] - corners[1])
    return center,[x_extent,y_extent,z_extent]

def main(pcd_path, output_path,extrinsic):
    
    json_path = pcd_path[:-4] + '.json'

    trans_mat = extrinsic
    # load pcd and annotations
    pcd, annotations = load_pcd_and_json(pcd_path, json_path)

    # trans points
    points_raw = np.array(pcd.points)
    points_new = trans_cloud(points_raw,trans_mat)
    save_name = output_path + '/' + os.path.basename(pcd_path)
    pcd_new = o3d.geometry.PointCloud()
    pcd_new.points = o3d.utility.Vector3dVector(points_new)
    o3d.io.write_point_cloud(save_name, pcd_new)

    # trans corners
    anno_save_name = save_name[:-4] + '.json'

    with open(anno_save_name,'w') as f:
        annotations_new = []
        for anno in annotations["annos"]:
            coordinate = anno["coordinate"]
            size = anno["size"]
            angles = anno["rotation"]
            # angles = quaternion_to_angle(quaternion)
            bbox = create_bbox_from_annotation(coordinate, size, angles, anno["category"])
            
            # trans start
            corner_points_pcd =  o3d.geometry.PointCloud()
            corner_points_raw = np.array(bbox.get_box_points())
            corner_points_new = trans_cloud(corner_points_raw,trans_mat)
            corner_points_pcd.points = o3d.utility.Vector3dVector(corner_points_new)           
            r_new = compute_rotation_matrix(corner_points_new)         
            center_new,extent_new = compute_extent(corner_points_new)
            angle_new = [0,r2yaw(r_new),0]
            # dump new results
            anno["coordinate"] = [x for x in center_new]
            anno["size"] = [x for x in extent_new]
            anno["rotation"] = [x for x in angle_new]
            annotations_new.append(anno)
            # for visualization
        newjson = {
            "FrameID": annotations["FrameID"],
            "channel": annotations["channel"],
            "fliepath": annotations["fliepath"],
            "annos": annotations_new
        }
        json.dump(newjson, f, indent=2)

if __name__ == "__main__":
    import glob
    
    path = r"D:\work\Software-motion\fcos3d\main-version\mmdetection3d\data\new data subset"
    output_path = r"D:\work\Software-motion\fcos3d\main-version\mmdetection3d\data\new eddition\lidar2cam"
    os.makedirs(output_path,exist_ok=True)
    pcds = glob.glob(path + "/*.pcd")
    for pcd in pcds:
        print(pcd)
        b_name, v_name, name, _, lname, _ = os.path.basename(pcd).split('.')
        lid_id = lid_names.index(name)
        extrinsic = extrinsics[img_names[lid_id]]
        main(pcd, output_path, extrinsic)
