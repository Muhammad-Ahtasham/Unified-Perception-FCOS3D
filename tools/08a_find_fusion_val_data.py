import os
import pickle as pkl

def make_val_set(data: dict) -> dict:
    out_dict = {'metainfo': data['metainfo']}
    anno_list = data['data_list']

    for anno in anno_list:
        pass

if __name__ == "__main__":
    fusion_train_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl"
    lane_train_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/"
    lane_val_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/"
    tlr_val_pkl = "/data24t_1/users/farquleet.farhat.gondal/data/nuscenes_kitti_yoloc/object_lane_tlr_nuscenes_rem_samples.pkl"
    bbox_val_pkl = "/data24t_1/owais.tahir/data/nuscenes_infos_val_kittiformat.pkl"
    bbox_train_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl"

    with open(fusion_train_pkl, 'rb') as infile:
        fusion_train_data = pkl.load(infile)

    with open(tlr_val_pkl, 'rb') as infile:
        tlr_val_data = pkl.load(infile)

    with open(bbox_val_pkl, 'rb') as infile:
        bbox_val_data = pkl.load(infile)

    with open(bbox_train_pkl, 'rb') as infile:
        bbox_train_data = pkl.load(infile)

    lane_train_samples = [f for f in os.listdir(os.path.join(lane_train_pth, "filename")) if f.endswith(".jpg")]
    lane_val_samples = [f for f in os.listdir(os.path.join(lane_val_pth, "filename")) if f.endswith(".jpg")]

    lane_fusion_train_samples = []
    tlr_val_samples = []
    bbox_val_samples = []
    bbox_train_samples = []

    for f in fusion_train_data['data_list']:
        if 'lane_infos' in f:
            fname = f['lane_infos']['filename'].strip().split("/")[-1]
            lane_fusion_train_samples.append(fname)

    for t in tlr_val_data['data_list']:
        if 'tlr_info' in t and len(t['tlr_info'])>0:
            fname = t['images']['CAM2']['img_path'].strip().split('/')[-1]
            tlr_val_samples.append(fname)

    for b in bbox_val_data['data_list']:
        fname = b['images']['CAM2']['img_path'].strip().split('/')[-1]
        bbox_val_samples.append(fname)

    for s in bbox_train_data['data_list']:
        fname = s['images']['CAM2']['img_path'].strip().split('/')[-1]
        bbox_train_samples.append(fname)

    lane_trainval_samples = [s for s in lane_train_samples if s not in lane_fusion_train_samples]

    lane_val_samples.extend(lane_trainval_samples)
    print(f"len(lane_val_samples): {len(lane_val_samples)}")
    print(f"len(tlr_val_samples): {len(tlr_val_samples)}")
    print(f"len(bbox_val_samples): {len(bbox_val_samples)}")
    print(f"len(bbox_train_samples): {len(bbox_train_samples)}")
    print(f"="*64)
    matching_lane_tlr = set(lane_val_samples) & set(tlr_val_samples)
    matching_lane_bbox = set(lane_val_samples) & set(bbox_val_samples)
    matching_tlr_bbox = set(tlr_val_samples) & set(bbox_val_samples)
    matching_tlr_bbox_train = set(tlr_val_samples) & set(bbox_train_samples)
    print(f"len(matching_lane_tlr): {len(matching_lane_tlr)}")
    print(f"len(matching_lane_bbox): {len(matching_lane_bbox)}")
    print(f"len(matching_tlr_bbox): {len(matching_tlr_bbox)}")
    print(f"len(matching_tlr_bbox_train): {len(matching_tlr_bbox_train)}")
    
    final_val_names = []
    final_val_names.extend(list(tlr_val_samples)[0:1100])
    final_val_names.extend(list(matching_lane_bbox)[0:1100])

    with open("lane_tlr_bbox_val_sample_names.txt", 'a') as outfile:
        for s in final_val_names:
            outfile.write(s + "\n")