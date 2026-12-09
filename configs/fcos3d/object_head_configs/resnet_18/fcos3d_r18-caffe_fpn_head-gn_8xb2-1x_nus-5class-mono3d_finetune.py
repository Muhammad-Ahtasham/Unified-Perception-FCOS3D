_base_ = './fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-5class-mono3d.py'
# model settings
# model = dict(
#     train_cfg=dict(
#         code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.05, 0.05]))
# optimizer
# optim_wrapper = dict(optimizer=dict(lr=0.0001))
resume = True
load_from = '/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/work_dirs_train/nuscenes_5class_start_level_0/new/epoch_21.pth'
