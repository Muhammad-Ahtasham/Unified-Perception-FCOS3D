import os
import json
import pickle as pkl
import numpy as np
import cv2
from tqdm import tqdm

def prepare_and_save_data(kitti_pkl_pth, condlane_pkl_pth, output_pkl_pth):
    search_keys = ['sample_idx', 'lidar_points', 'images', 'instances', 'cam_instances']
    search_data = {}
    data_list = []
    out_dict = {}
    with open(kitti_pkl_pth, 'rb') as f:
        kitti_data = pkl.load(f)
        kitti_metainfo = kitti_data['metainfo']
        kitti_sample = kitti_data['data_list'][0]

    for key in search_keys:
        if key not in kitti_sample:
            raise ValueError(f"Key {key} not found in kitti sample")
        else:
            search_data[key] = kitti_sample[key]

    with open(condlane_pkl_pth, 'rb') as f:
        for line in tqdm(f, desc="Processing"):
            lane_infos = json.loads(line)
            imname = lane_infos['filename']
            lane_infos['img_prefix'] = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/"
            jac_out = {}
            for k,v in search_data.items():
                if k == 'images':
                    v = v.copy()
                    v['CAM2'] = v['CAM2'].copy()
                    v['CAM2']['img_path'] = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/"+imname
                jac_out[k] = v
            jac_out['lane_infos'] = lane_infos
            data_list.append(jac_out)

    out_dict['metainfo'] = kitti_metainfo
    out_dict['data_list'] = data_list

    with open(output_pkl_pth, 'wb') as f:
        pkl.dump(out_dict, f)

if __name__ == "__main__":
    # kitti_pkl_pth = '.././data/kitti/kitti_infos_train.pkl'
    kitti_pkl_pth = '.././data/kitti/kitti_infos_val.pkl'
    # condlane_pkl_pth = "/data24t_1/owais.tahir/data/large_new_data_cropped_combined_train/large_new_data_cropped_combined_train.json"
    condlane_pkl_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/nuscenes_v1.0_trainval_for_condlane_test.json"
    output_pkl_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/nuscenes_v1.0_trainval_for_fcos3d_test.pkl"

    prepare_and_save_data(kitti_pkl_pth, condlane_pkl_pth, output_pkl_pth)