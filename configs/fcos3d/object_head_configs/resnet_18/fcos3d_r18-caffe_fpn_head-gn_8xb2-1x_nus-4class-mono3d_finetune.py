_base_ = './fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-4class-mono3d.py'
# model settings
# model = dict(
#     train_cfg=dict(
#         code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.05, 0.05]))
# optimizer
# optim_wrapper = dict(optimizer=dict(lr=0.0001))
resume = True
load_from = 'checkpoints/epoch_80.pth'
