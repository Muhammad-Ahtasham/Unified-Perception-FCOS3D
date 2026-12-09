import pickle
import os
import numpy as np


def calculate_alpha(yaw, x, z):
    """Alpha (observation angle) in [-pi, pi]."""
    alpha = yaw - np.arctan2(x, z)
    return np.arctan2(np.sin(alpha), np.cos(alpha))


def main():
    file_path = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/data/nuscenes_new/nuscenes_infos_train0.pkl'
    with open(file_path, 'rb') as file:
        data_nus = pickle.load(file)

    # ----- class remap: 10 -> 5 -----
    # 0: vehicle => car and truck-like (truck, bus, trailer, construction_vehicle)
    # 1: cycle (bicycle, motorcycle)
    # 2: pedestrian
    # 3: barrier-like (traffic_cone, barrier)
    class_mapping = {
        0: [0, 1, 3, 2, 4],
        1: [5, 6],
        2: [7],
        3: [8, 9]
    }
    # Build old_id -> new_id map
    oldid2newid = {}
    for new_id, old_ids in class_mapping.items():
        for oid in old_ids:
            oldid2newid[oid] = new_id

    # Desired new id->name (per your request)
    id2name = {
        0: 'vehicle',
        1: 'cycle',
        2: 'pedestrian',
        3: 'barrier'
    }
    # Also build name->id (what MMDet3D expects in metainfo['categories'])
    name2id = {v: k for k, v in id2name.items()}

    # ----- camera image base paths -----
    path_dict = {
   
                'CAM_FRONT':       '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_FRONT',
                'CAM_FRONT_RIGHT': '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_FRONT_RIGHT',
                'CAM_FRONT_LEFT':  '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_FRONT_LEFT',
                'CAM_BACK':        '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_BACK',
                'CAM_BACK_LEFT':   '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_BACK_LEFT',
                'CAM_BACK_RIGHT':  '/SoftwareMotion/bev-data/nuscenes/trainval/samples/CAM_BACK_RIGHT'        
    
    }

    data_list_nus = []
    count = 0

    for i, data in enumerate(data_nus['data_list']):
        # we’ll make one sample per camera (as your code does)
        for cam in data['images'].keys():
            new_data_dict = {
                'sample_idx': data['sample_idx'] + count,
                'token': data['token'],
                'timestamp': data['timestamp'],
                'ego2global': data['ego2global'],
                'images': [],
                'lidar_points': data['lidar_points'],
                'instances': [],
                'cam_instances': []
            }

            # ---- fix img path & intrinsics/extrinsics ----
            # image path prefix
            data['images'][cam]['img_path'] = os.path.join(
                path_dict[cam],
                data['images'][cam]['img_path']
            )

            # build a 4x4 cam2img from fx,cx,fy,cy already present
            fx = data['images'][cam]['cam2img'][0][0]
            cx = data['images'][cam]['cam2img'][0][2]
            fy = data['images'][cam]['cam2img'][1][1]
            cy = data['images'][cam]['cam2img'][1][2]

            cam2imag = [
                [fx, 0.0, cx, 0.0],
                [0.0, fy, cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ]

            data['images'][cam]['cam2img'] = cam2imag
            data['images'][cam]['lidar2cam'] = np.array(data['images'][cam]['lidar2cam'])
            data['images'][cam]['lidar2img'] = np.array(data['images'][cam]['cam2img']) @ data['images'][cam]['lidar2cam']

            # ---- relabel instances for this camera ----
            # collect per-image instances you were emitting as new_data_dict['instances']
            instanc = []

            # per-camera instances (2D+3D on that view)
            # data['cam_instances'][cam] is a list[inst]
            for j, inst in enumerate(data['cam_instances'][cam]):
                # remap labels
                inst['bbox_label']    = oldid2newid[inst['bbox_label']]
                inst['bbox_label_3d'] = oldid2newid[inst['bbox_label_3d']]

                # alpha (use bbox_3d: [x,y,z,dx,dy,dz,yaw] → yaw at -1, x at 0, z at 2)
                alpha = calculate_alpha(inst['bbox_3d'][-1], inst['bbox_3d'][0], inst['bbox_3d'][2])
                inst['alpha'] = alpha
                inst['occluded'] = 0
                inst['truncated'] = 0
                inst['difficulty'] = 0

                instanc.append(inst)

            # global instances (scene-level); keep them but remap as well
            for j, inst in enumerate(data['instances']):
                if inst['bbox_label'] == -1:
                        continue
                data['instances'][j]['bbox_label']    = oldid2newid[inst['bbox_label']]
                data['instances'][j]['bbox_label_3d'] = oldid2newid[inst['bbox_label_3d']]

            # ---- pack per your structure ----
            img_dict = {'CAM2': data['images'][cam]}
            caminst_dict = {'CAM2': data['cam_instances'][cam]}

            new_data_dict['images'] = img_dict
            new_data_dict['cam_instances'] = [caminst_dict]
            new_data_dict['instances'] = instanc  # per-image instances you’re exporting

            data_list_nus.append(new_data_dict)
            count += 1

    print("dataset length:", len(data_list_nus))

    # ---- rebuild metainfo (both directions provided) ----
    new_metainfo = {
        'dataset': data_nus['metainfo'].get('dataset', 'nuscenes'),
        'info_version': data_nus['metainfo'].get('info_version', ''),
        'version': data_nus['metainfo'].get('version', ''),
        # what MMDet3D typically expects (name -> id)
        'categories': name2id,
        # your requested (id -> name) kept as well for convenience
        'id2name': id2name
    }

    maindata_nus = {
        'metainfo': new_metainfo,
        'data_list': data_list_nus
    }

    # reduce data
    data_list = []
    for i, dat in enumerate(maindata_nus['data_list']):
        if i % 3 == 0:
            data_list.append(dat)

    new_data_nus = {
        'metainfo': maindata_nus['metainfo'],
        'data_list': data_list
    }

    print("dataset length reduced:", len(data_list))

    out_path = 'data/nuscenes_infos_train_56k_kittiformat_4class.pkl'
    with open(out_path, 'wb') as f:
        pickle.dump(new_data_nus, f)

    print("_______conversion nuscenes → kitti-style (4 classes) is done________")
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()
