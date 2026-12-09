import torch
import traceback
import warnings
from mmengine.runner import load_checkpoint
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS as MMDET3D_MODELS

# config_path = '/data8t_1/mahsa/mmdetection3d/tools/onnx/req/new_config_without_dcn.py'
# checkpoint_path = '/data8t_1/mahsa/mmdetection3d/tools/onnx/req/epoch_80_without_DCN.pth'
# onnx_output_path = '/data8t_1/mahsa/mmdetection3d/tools/onnx/req/epoch_80_without_DCN_1080_static____.onnx'
config_path = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/configs/fcos3d/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-mono3d.py'
checkpoint_path = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/work_dirs_nuscenes_56k_finetune_res18-nodcn_kitti/epoch_80.pth'
onnx_output_path = './tools/onnx/req/epoch80_r18_without_dcn_56k.onnx'

# config_path = '/SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/configs/fcos3d/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1_with_yolox_head.py'
# checkpoint_path = '/SoftwareMotion/camera-data/farquleet/model_works_dir/epoch_30.pth'
# onnx_output_path = './tools/onnx/req/yolox_epoch30.onnx'

# config_path = 'configs/fcos3d/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_lane_head_integrated.py'
# checkpoint_path = '/SoftwareMotion/camera-data/farquleet/works_dir/epoch_150.pth'
# onnx_output_path = './tools/onnx/req/yolox.onnx'

try:
    import mmdet3d
    import mmdet3d.models
    import mmdet3d.models.data_preprocessors
    print("Successfully imported mmdet3d modules.")
except ImportError as e:
    print(f"Error importing mmdet3d: {e}")
    exit(1)

try:
    init_default_scope('mmdet3d')
    print("Default scope set to 'mmdet3d'.")
except Exception as e:
    print(f"Error setting default scope: {e}")
    exit(1)

class FCOS3DExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.num_fpn_levels = model.neck.num_outs
        
        self.head_output_actual_types_in_order = ['cls_score', 'bbox_pred', 'dir_cls_pred', 'attr_pred', 'centerness']
        self.output_names_for_onnx = []
        self.active_output_indices_from_head = []

        self.active_output_indices_from_head.append(0) # cls_score
        for i in range(self.num_fpn_levels): self.output_names_for_onnx.append(f"cls_score_fpn{i}")
        
        self.active_output_indices_from_head.append(1) # bbox_pred
        for i in range(self.num_fpn_levels): self.output_names_for_onnx.append(f"bbox_pred_fpn{i}")
        
        self.active_output_indices_from_head.append(2) # dir_cls_pred
        for i in range(self.num_fpn_levels): self.output_names_for_onnx.append(f"dir_cls_pred_fpn{i}")
        
        if hasattr(model, 'bbox_head') and hasattr(model.bbox_head, 'pred_attrs') and model.bbox_head.pred_attrs:
            self.active_output_indices_from_head.append(3) # attr_pred
            for i in range(self.num_fpn_levels): self.output_names_for_onnx.append(f"attr_pred_fpn{i}")
        
        self.active_output_indices_from_head.append(4) # centerness
        for i in range(self.num_fpn_levels): self.output_names_for_onnx.append(f"centerness_fpn{i}")
        
        print(f"Wrapper configured for {len(self.output_names_for_onnx)} total output tensors.")
        print(f"Selected head output indices to process: {self.active_output_indices_from_head}")

    def forward(self, imgs_tensor):
        print(f"Wrapper input imgs_tensor shape: {imgs_tensor.shape}")
        
        batch_inputs_dict_for_model = {'imgs': imgs_tensor}
        feats = self.model.extract_feat(batch_inputs_dict_for_model) 
        
        print(f"Wrapper feats: type={type(feats)}, len={len(feats) if isinstance(feats, (list, tuple)) else 'N/A'}")
        if isinstance(feats, (list, tuple)):
            for i, f_tensor in enumerate(feats):
                print(f"  feat {i}: type={type(f_tensor)}, shape={f_tensor.shape if hasattr(f_tensor, 'shape') else 'N/A'}")
        else:
             print(f"  feats is not a list/tuple, actual type: {type(feats)}")
             if torch.is_tensor(feats):
                 print("Attempting to wrap single tensor feat in a tuple.")
                 feats = (feats,)
        
        if not isinstance(feats, tuple):
            warnings.warn(f"Feats from extract_feat is type {type(feats)}, converting to tuple for bbox_head.")
            feats = tuple(feats) if isinstance(feats, list) else (feats,)

        head_outputs_tuple_of_lists = self.model.bbox_head(feats)
        print(f"Wrapper head_outputs_tuple_of_lists: {len(head_outputs_tuple_of_lists)} groups (raw from head)")
        
        flat_outputs = []
        name_idx_counter = 0
        for head_idx_to_take in self.active_output_indices_from_head:
            output_list_per_type = head_outputs_tuple_of_lists[head_idx_to_take]
            current_type_name_for_print = self.head_output_actual_types_in_order[head_idx_to_take]

            print(f"  Processing output type '{current_type_name_for_print}' (from head index {head_idx_to_take}): {len(output_list_per_type)} FPN level tensors")
            
            is_attr_pred_type = (current_type_name_for_print == 'attr_pred')
            attr_is_active_in_model = (hasattr(self.model, 'bbox_head') and \
                                       hasattr(self.model.bbox_head, 'pred_attrs') and \
                                       self.model.bbox_head.pred_attrs)
            if is_attr_pred_type and not attr_is_active_in_model:
                 print(f"    Skipping placeholder for '{current_type_name_for_print}' as pred_attrs is False in model config.")
                 continue

            for j, tensor_fpn_level in enumerate(output_list_per_type):
                if name_idx_counter < len(self.output_names_for_onnx):
                    onnx_name = self.output_names_for_onnx[name_idx_counter]
                    print(f"    FPN level {j} (ONNX name: {onnx_name}): shape={tensor_fpn_level.shape}")
                    flat_outputs.append(tensor_fpn_level)
                    name_idx_counter += 1
                else:
                    warnings.warn(f"    Ran out of ONNX names. Skipping tensor from {current_type_name_for_print}, FPN level {j}.")

        print(f"Total flattened outputs: {len(flat_outputs)}")
        if len(flat_outputs) != len(self.output_names_for_onnx):
            warnings.warn(
                f"Mismatch: {len(flat_outputs)} flat outputs vs {len(self.output_names_for_onnx)} ONNX names. "
            )
            if len(flat_outputs) < len(self.output_names_for_onnx):
                self.output_names_for_onnx = self.output_names_for_onnx[:len(flat_outputs)]
        return tuple(flat_outputs)

cfg = Config.fromfile(config_path)

if hasattr(cfg.model, 'backbone') and hasattr(cfg.model.backbone, 'init_cfg'):
    cfg.model.backbone.init_cfg = None
else:
    warnings.warn("Could not find cfg.model.backbone.init_cfg to set to None.")

try:
    model = MMDET3D_MODELS.build(cfg.model)
    print("Model built successfully.")
except Exception as e:
    print(f"Error building model: {e}")
    traceback.print_exc()
    exit(1)

try:
    load_checkpoint(model, checkpoint_path, map_location='cpu')
    print("Checkpoint loaded successfully.")
except Exception as e:
    print(f"Error loading checkpoint: {e}")
    traceback.print_exc()
    exit(1)

model.eval()
wrapped_model = FCOS3DExportWrapper(model)

dummy_input_height = 928
dummy_input_width = 1600
# dummy_input_height = 1080
# dummy_input_width = 1920
dummy_imgs_tensor = torch.randn(1, 3, dummy_input_height, dummy_input_width)

print("\n--- Inspecting Wrapped Model Output ---")
output_names_for_onnx_export = wrapped_model.output_names_for_onnx
try:
    with torch.no_grad():
        outputs_from_wrapper = wrapped_model(dummy_imgs_tensor)
    print(f"Wrapped model outputs: {len(outputs_from_wrapper)} tensors")
    for i, out_tensor in enumerate(outputs_from_wrapper):
        # Ensure we don't go out of bounds if output_names_for_onnx_export was truncated
        if i < len(output_names_for_onnx_export):
            print(f"  Output {i} ({output_names_for_onnx_export[i]}): shape={out_tensor.shape}, type={type(out_tensor)}")
        else:
            print(f"  Output {i} (Name unavailable): shape={out_tensor.shape}, type={type(out_tensor)}")
except Exception as e:
    print(f"Error inspecting wrapped model outputs: {e}")
    traceback.print_exc()
    print("Exiting due to inspection failure.")
    exit(1)
    
print(f"\n--- Exporting model to {onnx_output_path} ---")

try:
    torch.onnx.export(
        wrapped_model,
        dummy_imgs_tensor,
        onnx_output_path,
        input_names=['imgs'],
        output_names=output_names_for_onnx_export,
        opset_version=13,
        do_constant_folding=True
    )
    print(f"Model exported successfully to {onnx_output_path}")
except Exception as e:
    print(f"Error during ONNX export: {e}")
    traceback.print_exc()




