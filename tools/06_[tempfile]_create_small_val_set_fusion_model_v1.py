import pickle as pkl

def create_test_set(data: dict):
    out_dict = dict()
    out_dict['data_list'] = []
    for sample in data['data_list']:
        if (
            'lane_infos' in sample
            and 'tlr_info' in sample
            and len(sample['tlr_info'])>0
        ):
            out_dict['data_list'].append(sample)
        if len(out_dict['data_list']) >= 200: break # only 200 samples in val set
        
    return out_dict


if __name__ == "__main__":
    full_pkl = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/object_lane_tlr_nuscenes_56k_filtered.pkl'
    out_pkl = '/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/temp_test_set.pkl'

    with open(full_pkl, 'rb') as infile:
        data = pkl.load(infile)

    test_dict = create_test_set(data)
    test_dict['metainfo'] = data['metainfo']

    with open(out_pkl, 'wb') as outfile:
        pkl.dump(test_dict, outfile)