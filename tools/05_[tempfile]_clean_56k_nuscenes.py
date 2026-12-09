import pickle as pkl

def filter_data(lane_data: dict, full_data: dict, matching: list, unmatching: list) -> dict:
    valid_data = list()
    for sample in full_data['data_list']:
        if len(sample['cam_instances'][0]['CAM2']) < 1: # skip empty CAM2 instances
            continue
        for cam in sample['images'].keys():
            im_name = sample['images'][cam]['img_path'].strip().split('/')[-1]
            if im_name in matching or im_name in unmatching:
                # reformat cam_instances per sample
                cam_instances = sample['cam_instances']
                cam_instances = cam_instances[0]
                sample['cam_instances'] = cam_instances
                valid_data.append(sample) # keep fltered and reformatted data
    return {'metainfo': full_data['metainfo'], 
            'data_list': valid_data}


def write_data(data: dict, out_pth: str):
    with open(out_pth, 'wb') as outfile:
        pkl.dump(data, outfile)


if __name__ == "__main__":
    lane_head_pkl = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_fcos3d_train.pkl'
    full_pkl = '/data8t_1/kimia/orginal_openmmlab/mmdetection3d/data/nuscenes_3head_kittiformat/object_lane_tlr_nuscenes_56k_model02.pkl'
    out_pkl = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl'

    with open(lane_head_pkl, 'rb') as infile:
        lane_data = pkl.load(infile)

    with open(full_pkl, 'rb') as infile:
        full_data = pkl.load(infile)

    lane_fcam_samples = [sample['lane_infos']['filename'].split('/')[-1] for sample in lane_data['data_list'] if '__CAM_FRONT__' in sample['lane_infos']['filename']]
    full_samples = [sample['images'][cam]['img_path'].split('/')[-1] for sample in full_data['data_list'] for cam in sample['images'].keys()]
    full_fcam_samples = [sample['images'][cam]['img_path'].split('/')[-1] for sample in full_data['data_list'] for cam in sample['images'].keys() if '__CAM_FRONT__' in sample['images'][cam]['img_path']]

    matching = list(set(lane_fcam_samples) & set(full_fcam_samples))
    unmatching = [f for f in full_samples if f not in matching]

    # print(f"len(lane_fcam_samples): {len(lane_fcam_samples)}")
    # print(f"len(full_fcam_samples: {len(full_fcam_samples)}")
    # print(f"len(matching): {len(matching)}")
    # print(f"len(umatching): {len(unmatching)}")

    valid_data = filter_data(lane_data, full_data, matching, unmatching)
    write_data(valid_data, out_pkl)