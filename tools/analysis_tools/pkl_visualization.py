# '''
import pickle

def print_dict_with_indent(data, indent_level=0):
    """
    递归打印字典，添加缩进
    :param data: 要打印的字典数据
    :param indent_level: 当前缩进级别，初始为0
    """
    indent = "\t" * indent_level
    if isinstance(data, dict):
        for key, value in data.items():
            print(f"{indent}{key}:")
            print_dict_with_indent(value, indent_level + 1)
    elif isinstance(data, list):
        for element in data:
            print_dict_with_indent(element, indent_level)
    else:
        print(f"{indent}{data}")

# 文件名，这里假设文件在当前目录下，你可以根据实际情况修改路径
file_path = "data/kitti/kitti_infos_val.pkl"

with open(file_path, 'rb') as f:
    data = pickle.load(f)

print_dict_with_indent(data)

# '''

'''
import numpy as np
from shapely.geometry import Polygon, LineString
import matplotlib.pyplot as plt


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


def rotated_iou(box1, box2):
    """
    计算两个旋转矩形的交并比（IoU）
    :param box1: 第一个旋转矩形，包含 (center, width, height, angle)
    :param box2: 第二个旋转矩形，包含 (center, width, height, angle)
    :return: 交并比（IoU）
    """
    poly1 = Polygon(create_rotated_box(box1[0], box1[1], box1[2], box1[3]))
    poly2 = Polygon(create_rotated_box(box2[0], box2[1], box2[2], box2[3]))
    if not poly1.is_valid or not poly2.is_valid:
        return 0
    intersection = poly1.intersection(poly2).area
    union = poly1.area + poly2.area - intersection
    if union == 0:
        return 0
    iou = intersection / union
    return iou


def plot_rotated_boxes(box1, box2):
    """
    绘制两个旋转矩形及其交集区域
    :param box1: 第一个旋转矩形，包含 (center, width, height, angle)
    :param box2: 第二个旋转矩形，包含 (center, width, height, angle)
    """
    poly1 = Polygon(create_rotated_box(box1[0], box1[1], box1[2], box1[3]))
    poly2 = Polygon(create_rotated_box(box2[0], box2[1], box2[2], box2[3]))
    intersection = poly1.intersection(poly2)

    fig, ax = plt.subplots()
    x, y = poly1.exterior.xy
    ax.plot(x, y, color='blue', label='Box 1')
    x, y = poly2.exterior.xy
    ax.plot(x, y, color='red', label='Box 2')
    if intersection.geom_type == 'Polygon':
        if not intersection.is_empty:
            x, y = intersection.exterior.xy
            ax.plot(x, y, color='green', label='Intersection')
    elif intersection.geom_type == 'LineString':
        x, y = intersection.xy
        ax.plot(x, y, color='green', label='Intersection')
    ax.set_aspect('equal', 'box')
    ax.legend()
    plt.title('Rotated Boxes and Their Intersection')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.show()


if __name__ == "__main__":
    box1 = ((0, 0), 4, 4, np.pi / 4)
    box2 = ((np.sqrt(4*2), 0), 2*np.sqrt(4*2), 2*np.sqrt(4*2), 0)
    iou = rotated_iou(box1, box2)
    print(f"IoU: {iou}")
    plot_rotated_boxes(box1, box2)

'''