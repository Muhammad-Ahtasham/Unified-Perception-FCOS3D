import pickle

ori_pkl_pth = "/data24t_1/users/farquleet.farhat.gondal/data/nuscenes_kitti_yoloc/object_lane_tlr_nuscenes_rem_samples.pkl"
out_pkl_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_rem_samples.pkl"

with open(ori_pkl_pth, 'rb') as infile:
    data = pickle.load(infile)

print(data.keys())
print(data['data_list'][0])