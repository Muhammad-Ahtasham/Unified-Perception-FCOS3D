import os
import pickle as pkl

seen = set()

def add_if_unique(entry, fname):
    if fname not in seen:
        out_dict['data_list'].append(entry)
        seen.add(fname)

if __name__ == "__main__":
    val_names_txt = "./lane_tlr_bbox_val_sample_names.txt"
    tlr_bbox_pth = "/data24t_1/users/farquleet.farhat.gondal/data/nuscenes_kitti_yoloc/object_lane_tlr_nuscenes_rem_samples.pkl"
    lane_train_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_train/nuscenes_v1.0_trainval_for_fcos3d_train.pkl"
    lane_val_pkl = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/nuscenes_v1.0_trainval_for_fcos3d_test.pkl"
    bbox_val_pkl = "/data24t_1/owais.tahir/data/nuscenes_infos_val_kittiformat.pkl"
    out_pkl_pth = "/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/fusion_model_2K_val_set.pkl"

    val_samples = []

    with open(val_names_txt, 'r') as infile:
        for line in infile:
            entry = line.strip()
            val_samples.append(entry)

    with open(tlr_bbox_pth, 'rb') as infile:
        tlr_bbox_data = pkl.load(infile)

    with open(lane_train_pkl, 'rb') as infile:
        lane_train_data = pkl.load(infile)

    with open(lane_val_pkl, 'rb') as infile:
        lane_val_data = pkl.load(infile)

    out_dict = {'data_list': []}
    out_dict['metainfo'] = tlr_bbox_data['metainfo']
    not_found_count = 0

    for tb in tlr_bbox_data['data_list']:
        im_pth = tb['images']['CAM2']['img_path'].strip()
        tb['images']['CAM2']['img_path'] = im_pth.replace('/SoftwareMotion/bev-data/', '/data24t_1/bev_data/') # /SoftwareMotion is on volcano, i am working on model02
        im_pth = tb['images']['CAM2']['img_path'].strip()
        fname = im_pth.split('/')[-1]
        cam_instances = tb['cam_instances'][0] # unpack cam_instances list
        if fname in val_samples:
            if not os.path.exists(im_pth):
                print(im_pth)
                not_found_count += 1
            if os.path.exists(im_pth):
                if len(tb['instances']) > 0: # skip samples that have no 3d bbox annotations
                    # tb['images']['CAM2']['img_path'] = im_pth.replace('/SoftwareMotion/bev-data/', '/data24t_1/bev_data/') # /SoftwareMotion is on volcano, i am working on model02
                    tb.update({'cam_instances': cam_instances}) # replace cam_instances with unpacked cam_instances, this format is required by the network pipeline
                    add_if_unique(tb, fname)

    for l in lane_train_data['data_list']:
        im_pth = l['images']['CAM2']['img_path'].strip()
        fname = im_pth.split('/')[-1]
        if fname in val_samples:
            if not os.path.exists(im_pth):
                not_found_count += 1
            if os.path.exists(im_pth):
                add_if_unique(l, fname)

    for l in lane_val_data['data_list']:
        im_pth = l['images']['CAM2']['img_path'].strip()
        fname = im_pth.split('/')[-1]
        if fname in val_samples:
            if not os.path.exists(im_pth):
                not_found_count += 1
            if os.path.exists(im_pth):
                add_if_unique(l, fname)
    print(f"count of files not found: {not_found_count}")
    print(f"len(out_dict['data_list']): {len(out_dict['data_list'])}")
    print(f"out_dict['metainfo']: {out_dict['metainfo']}")

    with open(out_pkl_pth, 'wb') as outfile:
        pkl.dump(out_dict, outfile)