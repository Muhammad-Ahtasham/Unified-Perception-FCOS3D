import os
import pickle as pkl
import json

if __name__ == '__main__':
    # pkl_file = '.././data/kitti/kitti_infos_val.pkl'
    # pkl_file = '/home/owais.tahir/data/kitti_dummy_data/kitti_filtered_and_modified.pkl'
    # pkl_file = '/home/owais.tahir/data/kitti_dummy_data/kitti_condlane_jac_test.pkl'
    # pkl_file = "/data8t_1/kimia/orginal_openmmlab/mmdetection3d/object_lane_tlr_nuscenes.pkl"
    # pkl_file = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_condlane_train.json'
    # pkl_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl"
    # lane_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_fcos3d_train.pkl"
    pkl_file = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/fusion_model_2K_val_set.pkl"

    # full_data = []
    # with open(pkl_file, 'r') as f:
    #     for line in f:
    #         line.strip()
    #         if line.strip():
    #             full_data.append(json.loads(line))

    with open(pkl_file, 'rb') as infile:
        data = pkl.load(infile)
    
    for s in data['data_list']:
        im_pth = s['images']['CAM2']['img_path']
        if "n015-2018-10-08-15-36-50+0800__CAM_FRONT__1538984302412460.jpg" in im_pth:
            print(s)
    # has_laneinfo = [f for f in full_data['data_list'] if f.get('lane_infos', None) is not None]
    # has_tlrinfo = [f for f in full_data['data_list'] if f.get('tlr_info', None) is not None and len(f['tlr_info'])>0]
    # no_laneinfo = [f for f in full_data['data_list'] if f.get('lane_infos', None) is None]
