import os
import json
import torch
from src.tokestrel import tokestrel
from src.utils import get_model, get_data

@torch.no_grad()
def main(args):
    model, config = get_model(args)
    data = get_data(config)

    for m in model.modules():
        m.tokestrel = "e2e"

    output = tokestrel(model, data, args, config)

if __name__ == "__main__":
    args = {
        'config': '/home/farquleet.farhat.gondal/mmdetection3d/configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py',
        'checkpoint': '/data24t_1/users/farquleet.farhat.gondal/ckpts/fusion_model/kimia_training_all_heads_run2/epoch_45.pth',
        'outdir': './onnx_out_with_trl',
        'dup_i': 1,
        'maxpool': True,
        'camera': 'front_fov120',
        'op_ver': 11, # onnx opset version
        }
    
    main(args)