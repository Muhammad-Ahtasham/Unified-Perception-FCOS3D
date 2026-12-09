"""
This script is for plotting the lanelines and roadsides
in 'runner_result.txt' on the images and saving them to disk.
It was originally created inside './visual_res/condlane_one_stage_xxxxx_xxx'
"""

import json
import os
import cv2
import random
import numpy as np

IM_H = 1080
IM_W = 1920

def extract_pts(res_pth: str, fname: str) -> dict:
    out_dict = dict()
    out_dict['fname'] = fname
    out_dict['lanelines'] = list()
    out_dict['roadsides'] = list()
    with open(res_pth, 'r') as infile:
        for i, line in enumerate(infile):
                data = json.loads(line.strip())
                if data['image_path'].split('/')[-1] == fname:
                    out_dict['im_pth'] = data['image_path']
                    if data['label'] == 'LANELINE':
                        out_dict['lanelines'].append(np.asarray([ [pt['x'], pt['y']] for pt in data['key_points']['points'] ]))
                    if data['label'] == 'ROADSIDE':
                        out_dict['roadsides'].append(np.asarray([ [pt['x'], pt['y']] for pt in data['key_points']['points'] ]))
    return out_dict

def save_vis(data: dict, out_pth: str):
    im_pth = os.path.join("/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/filename", data['fname'])
    im = cv2.imread(im_pth)
    if im.shape[0:2] != (IM_H, IM_W):
        im = cv2.resize(im, (IM_W, IM_H))

    for each_lane in data['lanelines']:
        if len(each_lane)>5:
            lane_sorted = each_lane[np.argsort(each_lane[:, 1])] # sort by y
            for i in range(len(lane_sorted)-1):
                curr_pt = tuple(lane_sorted[i].astype(int))
                nex_pt = tuple(lane_sorted[i+1].astype(int))
                cv2.line(im, curr_pt, nex_pt, color=(255,0,0), thickness=1)
                cv2.circle(im, curr_pt, radius=2, color=(255,0,0), thickness=2)

    for each_lane in data['roadsides']:
        if len(each_lane)>5:
            lane_sorted = each_lane[np.argsort(each_lane[:, 1])] # sort by y
            for i in range(len(lane_sorted)-1):
                curr_pt = tuple(lane_sorted[i].astype(int))
                nex_pt = tuple(lane_sorted[i+1].astype(int))
                cv2.line(im, curr_pt, nex_pt, color=(0,255,0), thickness=1)
                cv2.circle(im, curr_pt, radius=2, color=(0,255,0), thickness=2)

    cv2.imwrite(os.path.join(out_pth, data['fname']), im)   

if __name__ == "__main__":
    runner_fl = "/home/owais.tahir/mmdetection3d/work_dirs_test/fusion_model_v1/runner_result.txt"
    out_pth = "/home/owais.tahir/mmdetection3d/work_dirs_test/fusion_model_v1/rr_vis"
    os.makedirs(out_pth, exist_ok=True)

    samples = random.sample(os.listdir("/data24t_1/owais.tahir/data/nuscenes_v1.0_trainval_for_condlane_test/filename"), 10)

    for fname in samples:
        data = extract_pts(runner_fl, fname)
        save_vis(data, out_pth)