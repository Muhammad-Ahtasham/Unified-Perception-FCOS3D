import pickle as pkl

main_pkl = '/data8t_1/kimia/orginal_openmmlab/mmdetection3d/data/nuscenes_3head_kittiformat/nuscenes_infos_train_kittiformat.pkl'
lane_pkl = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_fcos3d_train.pkl'

with open(main_pkl, 'rb') as f:
    nus_main = pkl.load(f)

with open(lane_pkl, 'rb') as f:
    nus_lane = pkl.load(f)

main_samples = [sample['images']['CAM2']['img_path'].strip().split("/")[-1].split(".")[0] 
                for sample in nus_main['data_list']]
# filter out all samples except CAM_FRONT samples
main_frontcam_samples = [sample for sample in main_samples if "__CAM_FRONT__" in sample]
lane_frontcam_samples = [sample['lane_infos']['filename'].strip().split("/")[-1].split(".")[0] 
                         for sample in nus_lane['data_list']]

matching_samples = list(set(main_frontcam_samples) & set(lane_frontcam_samples))
unmatching_samples = list(set(main_frontcam_samples) | set(lane_frontcam_samples))

print(f"len(main_allcam_samples): {len(main_samples)}")
print(f"len(main_frontcam_samples): {len(main_frontcam_samples)}")
print(f"len(lane_frontcam_samples): {len(lane_frontcam_samples)}")
print("")
print(f"len(matching_samples): {len(matching_samples)}")
print(f"len(unmatching_samples): {len(unmatching_samples)}")
