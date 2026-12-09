#!/usr/bin/env python3

import torch
from mmengine import Config
from mmdet3d.registry import MODELS

def debug_lane_head():
    # Load config
    config_path = "configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py"
    cfg = Config.fromfile(config_path)
    
    # Build model
    model = MODELS.build(cfg.model)
    
    # Check if lane head exists
    print("=== Model Architecture Debug ===")
    print(f"Model type: {type(model)}")
    print(f"Has lane_head: {hasattr(model, 'lane_head')}")
    
    if hasattr(model, 'lane_head'):
        print(f"Lane head type: {type(model.lane_head)}")
        print(f"Lane head exists: {model.lane_head is not None}")
    else:
        print("❌ No lane_head found in model!")
    
    # Check if postprocessor exists
    print(f"Has post_processor: {hasattr(model, 'post_processor')}")
    if hasattr(model, 'post_processor'):
        print(f"Post processor type: {type(model.post_processor)}")
    else:
        print("❌ No post_processor found in model!")
    
    # Check model state dict for lane head weights
    state_dict = model.state_dict()
    lane_head_keys = [k for k in state_dict.keys() if 'lane_head' in k]
    print(f"\n=== Lane Head Weights in State Dict ===")
    print(f"Number of lane head parameters: {len(lane_head_keys)}")
    if lane_head_keys:
        print("Lane head parameters found:")
        for key in lane_head_keys[:10]:  # Show first 10
            print(f"  {key}")
        if len(lane_head_keys) > 10:
            print(f"  ... and {len(lane_head_keys) - 10} more")
    else:
        print("❌ No lane head parameters found in state dict!")
    
    # Check if model is in eval mode
    print(f"\n=== Model State ===")
    print(f"Model training mode: {model.training}")
    print(f"Lane head training mode: {model.lane_head.training if hasattr(model, 'lane_head') and model.lane_head else 'N/A'}")

if __name__ == "__main__":
    debug_lane_head()
