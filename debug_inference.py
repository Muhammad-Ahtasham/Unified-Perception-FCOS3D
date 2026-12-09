#!/usr/bin/env python3

import torch
import numpy as np
from mmengine import Config
from mmdet3d.registry import MODELS

def debug_inference_pipeline():
    # Load config
    config_path = "configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py"
    cfg = Config.fromfile(config_path)
    
    # Build model
    model = MODELS.build(cfg.model)
    model.eval()
    
    print("=== Inference Pipeline Debug ===")
    
    # Check if lane head exists and is working
    if hasattr(model, 'lane_head') and model.lane_head is not None:
        print("✅ Lane head exists")
        
        # Create dummy input to test lane head
        dummy_input = [torch.randn(1, 256, 32, 32) for _ in range(4)]  # 4 FPN levels
        
        try:
            with torch.no_grad():
                lane_output = model.lane_head(dummy_input)
            print("✅ Lane head forward pass successful")
            print(f"Lane output keys: {list(lane_output.keys())}")
            
            # Check if outputs contain the expected keys
            expected_keys = ['proposal_heatmap', 'line_mask', 'laneline_type', 'laneline_color', 'roadside_type']
            for key in expected_keys:
                if key in lane_output:
                    print(f"✅ {key}: {lane_output[key].shape}")
                else:
                    print(f"❌ Missing {key}")
                    
        except Exception as e:
            print(f"❌ Lane head forward pass failed: {e}")
    else:
        print("❌ Lane head not found")
    
    # Check postprocessor
    if hasattr(model, 'post_processor') and model.post_processor is not None:
        print("✅ Postprocessor exists")
        print(f"Postprocessor type: {type(model.post_processor)}")
        
        # Check postprocessor parameters
        print(f"Breakpoints threshold: {getattr(model.post_processor, 'breakpoints_thr', 'N/A')}")
        print(f"Key points size threshold: {getattr(model.post_processor, 'key_points_size_thr', 'N/A')}")
        print(f"Momentum score threshold: {getattr(model.post_processor, 'momentum_score_thr', 'N/A')}")
        
    else:
        print("❌ Postprocessor not found")
    
    # Check if model has the post_process method
    if hasattr(model, 'post_process'):
        print("✅ Model has post_process method")
    else:
        print("❌ Model missing post_process method")

if __name__ == "__main__":
    debug_inference_pipeline()
