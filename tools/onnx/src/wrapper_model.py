import torch
from torch.nn import functional as F
import numpy as np
class FusionModelWrapper(torch.nn.Module):
    def __init__ (self, args, config):
        super().__init__()
        self.model_cfg = config
        self.checkpoint = args['checkpoint']
        self.dup_i = args['dup_i']
        self.with_maxpool = args['maxpool']
        self.device = 'cuda'
        self.set_model()

    def set_model(self):
        from mmengine import DefaultScope
        DefaultScope.get_instance('mmdet3d', scope_name='mmdet3d') 
        # TODO: replace MMSyncBN with BN
        # import modules from string list.
        if self.model_cfg.get('custom_imports', None):
            from mmcv.utils import import_modules_from_strings
            import_modules_from_strings(**self.model_cfg['custom_imports'])
        # set cudnn_benchmark
        if self.model_cfg.get('cudnn_benchmark', False):
            torch.backends.cudnn.benchmark = True

        # build the model and load checkpoint
        from src.utils import init_model
        self.model = init_model(self.model_cfg,
                                self.checkpoint,
                                device=self.device)

    def cat_dup_i(self, data_dict):
        if self.dup_i <= 1:
            images = data_dict["image"]
            # print("images.shape: ", images.shape)
            from torchvision import transforms
            # images = images.permute(0, 3, 1, 2)
            images = transforms.Normalize(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0])(images)
            return images

        images = [data_dict["image"]]
        for i in range(1, self.dup_i):
            images.append(data_dict["image" + str(i + 1)])

        images = torch.cat(images)*1.0
        from torchvision import transforms
        # images = images.permute(0, 3, 1, 2)
        images = transforms.Normalize(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0])(images)

        return images

    def prepare_lane_proposals(self, lane_outputs):
        if self.tokestrel in ["e2e", "proposal", "net"] and self.with_maxpool:
            proposal = lane_outputs

            if "proposal_heatmap" in lane_outputs and "maxpool" not in proposal:
                hm_weight = torch.tensor([(i + 1) * (i + 1) for i in range(proposal["proposal_heatmap"].size(2))], 
                                        dtype=torch.float32).view(1, 1, proposal["proposal_heatmap"].size(2), 1).cuda()
                proposal["maxpool"] = F.max_pool2d(
                    hm_weight * (F.relu6(proposal["proposal_heatmap"] + 3.0, inplace=False) / 6.0),
                    (3, 3),
                    stride=1,
                    padding=1,
                )
                z_1 = F.relu6(proposal["proposal_heatmap"] + 3.0, inplace=False)/6.0
                z_2 = z_1 * hm_weight
                z_3 = (z_2 >= proposal["maxpool"]).float() * z_2
                z_4 = z_3 / hm_weight
                proposal["heat_nms_weight_by_relu6_proposal_heatmap"] = z_4

            if "line_mask" in proposal and "mask_maxpool" not in proposal:
                hm_weight = torch.tensor([(i + 1) * (i + 1) for i in range(proposal["line_mask"].size(2))], 
                                        dtype=torch.float32).view(1, 1, proposal["line_mask"].size(2), 1).cuda()
                proposal["mask_maxpool"] = F.max_pool2d(
                    hm_weight *(F.relu6(proposal["line_mask"] + 3.0, inplace=False)/ 6.0),
                    (3, 3),
                    stride=1,
                    padding=1,
                )
                z_6 = F.relu6(proposal["line_mask"] + 3.0, inplace=True)/6.0
                z_7 = hm_weight * z_6
                z_8 = (z_7 >= proposal["mask_maxpool"]).float()
                z_9 = z_8 * z_7
                z_10 = z_9 / hm_weight
                proposal["heat_nms_weight_by_relu6_line_mask"] = z_10
            
            z_12 = torch.exp(-proposal["proposal_offset"])
            z_13 = torch.exp(proposal["proposal_offset"])
            z_14 = torch.where(proposal["proposal_offset"] >=0 , 1/(1+z_12), z_13/(1+z_13))
            proposal["sigmoid_proposal_offset"] = z_14 * 2 - 1
            z_15 = torch.exp(-proposal["line_mask"])
            z_16 = torch.exp(proposal["line_mask"])
            z_17 = torch.where(proposal["line_mask"] >=0, 1/(1+z_15), z_16/(1+z_16))
            proposal["sigmoid_line_mask"] = z_17
            z_18 = proposal["laneline_field"]
            z_18_h, z_18_w = z_18.shape[-2:]
            z_18_num_row_point = z_18_w * 2
            batch_size = z_18.shape[0]  # Dynamically get batch size
            proposal["laneline_vec_field"] = z_18.reshape(batch_size, -1, 2, z_18_h, z_18_w).permute(0, 1, 3, 4, 2).reshape(batch_size, -1, z_18_h, z_18_num_row_point)
            z_19 = proposal["roadside_field"]
            z_19_h, z_19_w = z_19.shape[-2:]
            z_19_num_row_point = z_19_w * 2
            proposal["roadside_vec_field"] = z_19.reshape(batch_size, -1, 2, z_19_h, z_19_w).permute(0, 1, 3, 4, 2).reshape(batch_size, -1, z_19_h, z_19_num_row_point)
            z_20 = proposal["laneline_inv_vector_field"]
            z_20_h, z_20_w = z_20.shape[-2:]
            z_20_num_row_point = z_20_w * 2
            proposal["field_pass_simp_laneline_inv_vector_field"] = z_20.reshape(batch_size, -1, 2, z_20_h, z_20_w).permute(0, 1, 3, 4, 2).reshape(batch_size, -1, z_20_h, z_20_num_row_point)
            z_21 = proposal["roadside_length"]
            z_21_h = z_21.shape[-2]
            z_22 = z_21 + 3.0
            z_23 = F.relu6(z_22, inplace=False)
            z_24 = z_23 / 6.0
            proposal["scale_length_roadside_length"] = z_24 * z_21_h

            del proposal["roadside_field"]
            del proposal["roadside_length"]
            del proposal["laneline_inv_vector_field"]
            del proposal["proposal_heatmap"]
            del proposal["proposal_offset"]
            del proposal["maxpool"]
            del proposal["mask_maxpool"]
            del proposal["line_mask"]

        return lane_outputs

    def prepare_trls_bbox_proposals(self, trls_outputs):
        """Optional preprocessing for trls head (can be identity passthrough)."""
        # If you don’t have special postprocessing, just return
        return trls_outputs
    
    def forward(self, *args, **kwargs):
        if self.tokestrel == "e2e":
            image = self.cat_dup_i(kwargs)
            x = self.model.extract_feat(image)
            trls_output = self.model.trls_bbox_head.forward(x)
            outputs = self.model.forward_tokestrel(*args, **kwargs)
            outputs = self.prepare_lane_proposals(outputs) 

            outputs['trl_conv_cls_0'] = trls_output[0][0]
            outputs['trl_conv_reg_0'] = trls_output[1][0]
            outputs['trl_conv_obj_0'] = trls_output[2][0]

            outputs['trl_conv_cls_1'] = trls_output[0][1]
            outputs['trl_conv_reg_1'] = trls_output[1][1]
            outputs['trl_conv_obj_1'] = trls_output[2][1]

            outputs['trl_conv_cls_2'] = trls_output[0][2]
            outputs['trl_conv_reg_2'] = trls_output[1][2]
            outputs['trl_conv_obj_2'] = trls_output[2][2]

            # cropped = self.crop(imgae)
            # kwargs['image'] = cropped
            kwargs['image'] = image
    
        else:
            
            outputs = self.model.forward_tokestrel(*args, **kwargs)
            outputs = self.prepare_lane_proposals(outputs) # further processing lane outputs
           
            
            x = self.model.extract_feat(args[0])
            trls_output = self.model.trls_bbox_head.forward(x)
            
            outputs['trl_conv_cls_0'] = trls_output[0][0]
            outputs['trl_conv_reg_0'] = trls_output[1][0]
            outputs['trl_conv_obj_0'] = trls_output[2][0]

            outputs['trl_conv_cls_1'] = trls_output[0][1]
            outputs['trl_conv_reg_1'] = trls_output[1][1]
            outputs['trl_conv_obj_1'] = trls_output[2][1]

            outputs['trl_conv_cls_2'] = trls_output[0][2]
            outputs['trl_conv_reg_2'] = trls_output[1][2]
            outputs['trl_conv_obj_2'] = trls_output[2][2]
            
            
        return outputs
        
