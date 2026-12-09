import os
import json
import torch
import numpy as np
from argparse import ArgumentParser

import mmcv
from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmengine.registry import MODELS as MMENGINE_MODELS
from mmdet3d.registry import MODELS as MMDET3D_MODELS

from src.wrapper_model import FusionModelWrapper


def parse_args():
    # placeholder function for parsing command-line arguments
    pass

def init_model(config, checkpoint=None, device='cuda:0'):
    """Initialize a model from config file.

    Args:
        config (str or :obj:`mmcv.Config`): Config file path or the config
            object.
        checkpoint (str, optional): Checkpoint path. If left as None, the model
            will not load any weights.
        device (str, optional) CPU/CUDA device option. Default 'cuda:0'.
            Use 'cpu' for loading model on CPU.
    Returns:
        nn.Module: The constructed model.
    """
    if isinstance(config, str):
        config = Config.fromfile(config)
    elif not isinstance(config, Config):
        raise TypeError('config must be a filename or Config object, '
                        'but got {}'.format(type(config)))
    config.model.train_cfg = None
    if config.model.get('pretrained') is not None:
        config.model.pretrained = None
    model = MMDET3D_MODELS.build(config.model)
    if config.get('fp16'):
        wrap_fp16_model(model)
    if checkpoint is not None:
        map_loc = 'cpu' if device == 'cpu' else None
        checkpoint = load_checkpoint(model, checkpoint, map_location=map_loc)
        if 'CLASSES' in checkpoint.get('meta', {}):
            model.CLASSES = checkpoint['meta']['CLASSES']
        if 'PALETTE' in checkpoint.get('meta', {}):
            model.PALETTE = checkpoint['meta']['PALETTE']
    # an illegal memory access would be encountered for F.gelu once fusing
    # model = fuse_conv_bn(model)

    model.cfg = config  # save the config in the model for convenience
    model.to(device)
    return model


def get_model(args):
    config = Config.fromfile(args['config'])
    model = FusionModelWrapper(args, config)
    model.eval()
    return model, config

def get_data(config, device='cuda:0', camera='front_fov120'):
    #dummy input image for now
    dummy_input_height = 896
    dummy_input_width = 1600

    dummy_img = torch.randn(1, 3, dummy_input_height, dummy_input_width, dtype=torch.float32, device=device)
    
    return dummy_img


# def model_infer(model, data, dup_i, *args, **kwargs):
#     # proposal_i = {"image": torch.from_numpy(batch).cuda()}
#     proposal_i = {"image": data}
#     for i in range(1, dup_i):
#         proposal_i["image" + str(i + 1)] = proposal_i["image"]

#     # lane_o = model(*args, **kwargs, **proposal_i)
#     lane_o, bbox_o = model(*args, **kwargs, **proposal_i)

#     outputs = {
#         "proposal": {
#             "input": proposal_i,
#             "output": lane_o,
#             "bbox_output": bbox_o,
#         }
#     }

#     # if not isinstance(lane_o, dict):
#     #     lane_o, detect_i, detect_o = lane_o
#     #     outputs["proposal"]["output"] = lane_o
#     #     outputs["detect"] = {
#     #         "input": detect_i,
#     #         "output": detect_o,
#     #     }

#     # else:
#     outputs = {"net": outputs["proposal"]}
    
#     return outputs
def model_infer(model, data, dup_i, *args, **kwargs):
    proposal_i = {"image": data}
    for i in range(1, dup_i):
        proposal_i["image" + str(i + 1)] = proposal_i["image"]

    outputs = model(*args, **kwargs, **proposal_i)

    outputs = {
        "proposal": {
            "input": proposal_i,
            "output": outputs,
        }
    }

    # if not isinstance(lane_o, dict):
    #     lane_o, detect_i, detect_o = lane_o
    #     outputs["proposal"]["output"] = lane_o
    #     outputs["detect"] = {
    #         "input": detect_i,
    #         "output": detect_o,
    #     }

    # else:
    outputs = {"net": outputs["proposal"]}
    
    return outputs