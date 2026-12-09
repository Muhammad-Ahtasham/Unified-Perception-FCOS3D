_base_ = './fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-mono3d.py'
# model settings
model = dict(
    train_cfg=dict(
        code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.05, 0.05]))
# optimizer
# optim_wrapper = dict(optimizer=dict(lr=0.0001))
resume = True
# load_from = './fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_20210715_235813-4bed5239.pth'
# load_from = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/work_dirs_nuscenes_20k_finetune_res18-nodcn_kitti/epoch_55.pth'
load_from = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/work_dirs_nuscenes_56k_finetune_res18-nodcn_kitti_newfpn/epoch_45.pth'
