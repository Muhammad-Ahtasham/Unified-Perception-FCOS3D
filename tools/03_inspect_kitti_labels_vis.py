import cv2
import numpy as np
import os


if __name__ == "__main__":
    labels_dir = "/home/owais.tahir/data/kitti_dummy_data/laneline"
    for label_file in os.listdir(labels_dir):
        label_path = os.path.join(labels_dir, label_file)
        label = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
        print(f"max: {np.max(label)}, min: {np.min(label)}, unique: {np.unique(label)}")
