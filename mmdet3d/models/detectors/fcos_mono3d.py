# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, Union

from torch import Tensor
import torch
import numpy as np
# import cv2
import copy

from mmdet3d.registry import MODELS
from mmdet3d.utils import ConfigType, OptConfigType, OptMultiConfig
from ...structures.det3d_data_sample import SampleList
from .single_stage_mono3d import SingleStageMono3DDetector
from mmdet3d.utils import OptInstanceList
from mmengine.structures import InstanceData


# SAVE_DEBUG_COUNTER = 0
# SAVE_DEBUG_MAX = 3

@MODELS.register_module()
class FCOSMono3D(SingleStageMono3DDetector):
    r"""`FCOS3D <https://arxiv.org/abs/2104.10956>`_ for monocular 3D object detection.

    Currently please refer to our entry on the
    `leaderboard <https://www.nuscenes.org/object-detection?externalData=all&mapData=all&modalities=Camera>`_.

    Args:
        backbone (:obj:`ConfigDict` or dict): The backbone config.
        neck (:obj:`ConfigDict` or dict): The neck config.
        bbox_head (:obj:`ConfigDict` or dict): The bbox head config.
        train_cfg (:obj:`ConfigDict` or dict, optional): The training config
            of FCOS. Defaults to None.
        test_cfg (:obj:`ConfigDict` or dict, optional): The testing config
            of FCOS. Defaults to None.
        data_preprocessor (:obj:`ConfigDict` or dict, optional): Config of
            :class:`DetDataPreprocessor` to process the input data.
            Defaults to None.
        init_cfg (:obj:`ConfigDict` or list[:obj:`ConfigDict`] or dict or
            list[dict], optional): Initialization config dict.
            Defaults to None.
    """  # noqa: E501

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 lane_head: ConfigType = None,
                 lane_loss: ConfigType = None,
                 trls_bbox_head: ConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 post_processor={},
                 finetune_break_point_head=None,
                 finetune_aux_head=None,
                 gt_indices={},
                 ignore_lane_head=True) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        if ignore_lane_head:
            lane_head = None
            lane_loss = None

        if lane_head is not None:
            self.lane_head = MODELS.build(lane_head)

            self.train_cfg = train_cfg
            self.test_cfg = test_cfg

            self.finetune_break_point_head = finetune_break_point_head
            self.finetune_aux_head = finetune_aux_head
            self.gt_indices = gt_indices

            if test_cfg is not None and "out_scale" in test_cfg.keys():
                self.output_scale = test_cfg["out_scale"]
            else:
                self.output_scale = 4

            self.freeze()

            post_processor_type = post_processor.pop("type", "")
            if "beta" in post_processor_type:
                from ...core.post_processing import CondLanePostProcessorBeta as PostProcess
            else:
                from ...core.post_processing import CondLanePostProcessor as PostProcess
            self.post_processor = PostProcess(**post_processor)
        else:
            self.lane_head = None

        if lane_loss is not None:
            self.lane_loss = MODELS.build(lane_loss)

        self.backbone = MODELS.build(backbone)

        if neck is not None:
            self.neck = MODELS.build(neck)

        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = MODELS.build(bbox_head)

        if trls_bbox_head is not None:
            trls_bbox_head.update(train_cfg=train_cfg)
            trls_bbox_head.update(test_cfg=test_cfg)
            self.trls_bbox_head = MODELS.build(trls_bbox_head)

        else:
            self.trls_bbox_head = None

    def freeze(self):
        if self.finetune_break_point_head:
            for name, p in self.named_parameters():
                if "break" not in name:
                    p.requires_grad = False
            self.eval()
            self.head.break_point_head.train()
        if self.finetune_aux_head:
            self.ft_modules = [
                self.head.property_mask_head,
                self.head.property_fc,
                self.head.cls_mpl,
            ]
            for name, p in self.named_parameters():
                p.requires_grad = False
            for ft_module in self.ft_modules:
                for name, p in ft_module.named_parameters():
                    p.requires_grad = True

    def batch_stack(self, batch_data_samples, training=None, device=None):
        ignore_laneline = torch.stack(
            [torch.as_tensor(ds.lane_infos['ignore_laneline'], dtype=torch.bool, device=device) for ds in
             batch_data_samples])
        ignore_roadside = torch.stack(
            [torch.as_tensor(ds.lane_infos['ignore_roadside'], dtype=torch.bool, device=device) for ds in
             batch_data_samples])
        laneline_gt_hm = torch.stack(
            [torch.as_tensor(ds.lane_infos['laneline_gt_hm'], device=device) for ds in batch_data_samples])
        roadside_gt_hm = torch.stack(
            [torch.as_tensor(ds.lane_infos['roadside_gt_hm'], device=device) for ds in batch_data_samples])
        if training:
            laneline_start_point_off = torch.stack(
                [torch.as_tensor(ds.lane_infos['laneline_start_point_off'], device=device) for ds in
                 batch_data_samples])  # not during inference
            roadside_start_point_off = torch.stack(
                [torch.as_tensor(ds.lane_infos['roadside_start_point_off'], device=device) for ds in
                 batch_data_samples])  # not during inference
            laneline_attr = torch.stack([torch.as_tensor(ds.lane_infos['laneline_attr'], device=device) for ds in
                                         batch_data_samples])  # not during inference
            roadside_attr = torch.stack([torch.as_tensor(ds.lane_infos['roadside_attr'], device=device) for ds in
                                         batch_data_samples])  # not during inference
        else:
            laneline_start_point_off, roadside_start_point_off = None
            laneline_attr, roadside_attr = None

        return dict(
            ignore_laneline=ignore_laneline,
            ignore_roadside=ignore_roadside,
            laneline_gt_hm=laneline_gt_hm,
            laneline_start_point_off=laneline_start_point_off,
            roadside_gt_hm=roadside_gt_hm,
            roadside_start_point_off=roadside_start_point_off,
            laneline_attr=laneline_attr,
            roadside_attr=roadside_attr,
        )

    def batch_field_dict(self, batch_data_samples, field_key, device=None):
        field_dicts = [ds.lane_infos[field_key] for ds in batch_data_samples]
        batched = {}
        for subkey in field_dicts[0].keys():
            vals = [torch.from_numpy(fd[subkey]).to(device) if isinstance(fd[subkey], np.ndarray) else fd[subkey] for fd
                    in field_dicts]
            batched[subkey] = torch.stack(vals)
        return batched

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:

        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        losses = {}

        x = self.extract_feat(batch_inputs)
        losses1 = self.bbox_head.loss(x, batch_data_samples)
        losses.update(losses1)
        if self.trls_bbox_head is not None:
            losses2 = self.trls_bbox_head.loss(x, batch_data_samples)
            losses.update(losses2)

        return losses

    def add_pred_to_datasample(
            self,
            data_samples: SampleList,
            lane_predictions,
            data_instances_3d: OptInstanceList = None,
            data_instances_2d: OptInstanceList = None,
    ) -> SampleList:
        """Convert results list to `Det3DDataSample`.

        Args:
            data_samples (list[:obj:`Det3DDataSample`]): The input data.
            data_instances_3d (list[:obj:`InstanceData`], optional): 3D
                Detection results of each image. Defaults to None.
            data_instances_2d (list[:obj:`InstanceData`], optional): 2D
                Detection results of each image. Defaults to None.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input. Each Det3DDataSample usually contains
            'pred_instances_3d'. And the ``pred_instances_3d`` normally
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels_3d (Tensor): Labels of 3D bboxes, has a shape
              (num_instances, ).
            - bboxes_3d (Tensor): Contains a tensor with shape
              (num_instances, C) where C >=7.

            When there are 2D prediction in some models, it should
            contains  `pred_instances`, And the ``pred_instances`` normally
            contains following keys.

            - scores (Tensor): Classification scores of image, has a shape
              (num_instance, )
            - labels (Tensor): Predict Labels of 2D bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Contains a tensor with shape
              (num_instances, 4).
        """

        assert (data_instances_2d is not None) or \
               (data_instances_3d is not None), \
            'please pass at least one type of data_samples'

        if data_instances_2d is None:
            data_instances_2d = [
                InstanceData() for _ in range(len(data_instances_3d))
            ]

        # if data_instances_3d is None:
        #     data_instances_3d = [
        #         InstanceData() for _ in range(len(data_instances_2d))
        #     ]

        if lane_predictions is None:
            lane_predictions = [
                dict(laneline=[], roadside=[]) for _ in range(len(data_samples))
            ]

        for i, data_sample in enumerate(data_samples):
            if data_instances_3d is not None:
                data_sample.pred_instances_3d = data_instances_3d[i]
            data_sample.pred_instances = data_instances_2d[i]
            data_sample.lane_predictions = lane_predictions[i]

        return data_samples

    def predict(self,
                batch_inputs_dict: Dict[str, Tensor],
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                'imgs' keys

                - imgs (torch.Tensor: Image of each sample.

            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input. Each Det3DDataSample usually contains
            'pred_instances_3d'. And the ``pred_instances_3d`` normally
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels_3d (Tensor): Labels of 3D bboxes, has a shape
              (num_instances, ).
            - bboxes_3d (Tensor): Contains a tensor with shape
              (num_instances, C) where C >=7.

            When there are 2D prediction in models, it should
            contains  `pred_instances`, And the ``pred_instances`` normally
            contains following keys.

            - scores (Tensor): Classification scores of image, has a shape
              (num_instance, )
            - labels (Tensor): Predict Labels of 2D bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Contains a tensor with shape
              (num_instances, 4).
        """
        x = self.extract_feat(batch_inputs_dict)
        # bbox_head predictions
        bbox_results_list, bbox_results_list_2d = [], []
        bbox_results_list, bbox_results_list_2d = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)

        predictions = super().add_pred_to_datasample(
            batch_data_samples,
            bbox_results_list,
            bbox_results_list_2d)

        if self.trls_bbox_head is not None:
            results_list_2d = self.trls_bbox_head.predict(
                x, batch_data_samples, rescale=rescale)

            for i, data_sample in enumerate(predictions):
                data_sample.tlr_pred_instances = results_list_2d[i]

            if self.lane_head is None:
                return predictions

        front_idxs = [i for i, s in enumerate(batch_data_samples)
                      if "__CAM_FRONT__" in str(s.metainfo['sub_img_name']) and s.metainfo[
                          'has_laneinfo'] == True]  # find front-cam indices since lane head only uses front-cam images

        if len(front_idxs) > 0:
            # todo: write separate forward methods for when lane_infos is not None and when it is None (using just bbox_head)
            if (
                    hasattr(batch_data_samples[front_idxs[0]], 'lane_infos')
                    and batch_data_samples[front_idxs[0]].lane_infos is not None
                    and hasattr(self, 'lane_head')
                    and hasattr(self, 'lane_loss')
            ):
                x_front = [feat[front_idxs] for feat in x]  # front-cam features
                lane_samples = [batch_data_samples[i] for i in front_idxs]  # front-cam samples
                lane_results = self.lane_head.forward_test(x_front)  # lane head inference
                batch_img_metas = [s.metainfo for s in lane_samples]

                lane_predictions = self.post_process(lane_results, batch_img_metas)

                # predictions = self.add_pred_to_datasample(lane_samples,
                #                                         lane_predictions,
                #                                         bbox_results_list,
                #                                         bbox_results_list_2d)

                for i, idx in enumerate(front_idxs):
                    predictions[idx].set_field(
                        lane_predictions[i], 'lane_predictions'
                    )
            else:
                # if lane head exists but lane_infos missing, set empty predictions
                for idx in front_idxs:
                    predictions[idx].set_field({}, 'lane_predictions')

        # empty lane predictions for non-front cams (eval pipeline expects 'lane_predictions' key for every sample)
        for sample in predictions:
            if not hasattr(sample, 'lane_predictions'):
                sample.set_field({'dummy_field': 0}, 'lane_predictions')

        return predictions

    def forward(self, inputs, data_samples=None, mode='loss', **kwargs):
        if mode == 'loss':
            return self.forward_train(inputs, data_samples, **kwargs)
        elif mode == 'predict':
            return self.predict(inputs, data_samples, **kwargs)

    def forward_train_old(self, batch_inputs_dict: dict, batch_data_samples: SampleList, **kwargs):
        """
        This method passes all the images in every batch (can be from any cam) to all heads.
        It has been taken out of the execution pipeline because lane head is designed to process
        only front-cam images.
        """

        device = batch_inputs_dict['imgs'].device
        det_losses = {}
        # pass images through backbone and neck
        x = self.extract_feat(batch_inputs_dict)

        # compute bbox_head losses
        det_losses = self.bbox_head.loss(x, batch_data_samples, **kwargs)
        if self.trls_bbox_head is not None:
            outs = self.trls_bbox_head.forward(x)

            outputs = unpack_gt_instances(batch_data_samples, 'tlr')
            (batch_gt_instances, batch_gt_instances_ignore, batch_img_metas) = outputs

            loss_inputs = outs + (batch_gt_instances, batch_img_metas,
                                  batch_gt_instances_ignore)
            losses2 = self.trls_bbox_head.loss_by_feat(*loss_inputs)
            det_losses.update(losses2)
        # todo: write separate forward methods for when lane_infos is not None and when it is None (using just bbox_head)
        if (
                hasattr(batch_data_samples[0], 'lane_infos')
                and batch_data_samples[0].lane_infos is not None
                and hasattr(self, 'lane_head')
                and hasattr(self, 'lane_loss')
        ):
            # batch lane info for loss compuatation (todo: move this to the data preparation pipeline)
            if self.training:
                batched_lane_info = self.batch_stack(batch_data_samples, training=True, device=device)
                batched_laneline_field = self.batch_field_dict(batch_data_samples, 'laneline_field', device=device)
                batched_roadside_field = self.batch_field_dict(batch_data_samples, 'roadside_field', device=device)
            else:
                batched_lane_info = self.batch_stack(batch_data_samples, training=False, device=device)

            lane_loss_kwargs = dict(
                **batched_lane_info,
                laneline_field=batched_laneline_field,
                roadside_field=batched_roadside_field,
            )

            # pass feats through lane head
            lane_output = self.lane_head.forward_train(x)
            # compute lane losses
            lane_losses = self.lane_loss(lane_output, None, **lane_loss_kwargs)
            # add lane losses to detection losses
            det_losses.update(lane_losses)

        return det_losses

    def forward_train(self, batch_inputs_dict: dict, batch_data_samples: SampleList, **kwargs):
        """
        This method filters out the front-cam images and features for training lane head.
        bbox_head and tlr_head process all the images and features since they are
        designed to process images/features from any cam.
        """

        device = batch_inputs_dict['imgs'].device

        # pass images through backbone and neck
        x = self.extract_feat(batch_inputs_dict)

        losses = {}

        # compute bbox_head losses
        det_losses = self.bbox_head.loss(x, batch_data_samples, **kwargs)
        losses.update(det_losses)

        # compute trl_head losses
        if self.trls_bbox_head is not None:
            outs = self.trls_bbox_head.forward(x)

            outputs = unpack_gt_instances(batch_data_samples, 'tlr')
            (batch_gt_instances, batch_gt_instances_ignore, batch_img_metas) = outputs

            loss_inputs = outs + (batch_gt_instances, batch_img_metas,
                                  batch_gt_instances_ignore)
            losses2 = self.trls_bbox_head.loss_by_feat(*loss_inputs)
            losses.update(losses2)

            if self.lane_head is None:
                return losses

        # compute lane_head losses
        front_idxs = [i for i, s in enumerate(batch_data_samples)
                      if "__CAM_FRONT__" in str(s.metainfo['sub_img_name']) and s.metainfo[
                          'has_laneinfo'] == True]  # find front-cam indices since lane head only uses front-cam images

        if len(front_idxs) > 0:
            # todo: write separate forward methods for when lane_infos is not None and when it is None (using just bbox_head)
            if (
                    hasattr(batch_data_samples[front_idxs[0]], 'lane_infos')
                    and batch_data_samples[front_idxs[0]].lane_infos is not None
                    and hasattr(self, 'lane_head')
                    and hasattr(self, 'lane_loss')
            ):
                # imgs_front = batch_inputs_dict['imgs'][front_idxs] # front-cam samples
                x_front = [feat[front_idxs] for feat in x]  # front-cam features

                # batch lane info for loss compuatation (todo: move this to the data preparation pipeline)
                lane_samples = [batch_data_samples[i] for i in front_idxs]
                if self.training:
                    batched_lane_info = self.batch_stack(lane_samples, training=True, device=device)
                    batched_laneline_field = self.batch_field_dict(lane_samples, 'laneline_field', device=device)
                    batched_roadside_field = self.batch_field_dict(lane_samples, 'roadside_field', device=device)
                else:
                    batched_lane_info = self.batch_stack(lane_samples, training=False, device=device)

                lane_loss_kwargs = dict(
                    **batched_lane_info,
                    laneline_field=batched_laneline_field,
                    roadside_field=batched_roadside_field,
                )

                # pass feats through lane head
                lane_output = self.lane_head.forward_train(x_front)
                # compute lane losses
                lane_losses = self.lane_loss(lane_output, None, **lane_loss_kwargs)
                # add lane losses to detection losses
                losses.update(lane_losses)

        return losses

    def forward_tokestrel(self, *args, **kwargs):
        mode = self.tokestrel
        assert mode in ["e2e", "proposal", "net"]

        outputs = dict()

        if mode in ["proposal", "net"]:
            feats = self.extract_feat(args[0])
            if self.lane_head:
                lane = self.lane_head.proposal_head(feats)
                outputs.update(lane)
            if self.bbox_head:
                bbox = self.bbox_head.forward(feats)
                self._flatten_bbox_outputs(bbox, outputs)
        else:  # mode == "e2e"
            feats = self.extract_feat(kwargs["image"])
            if self.lane_head:
                lane = self.lane_head.forward_test(feats)
                outputs.update(lane)
            if self.bbox_head:
                bbox = self.bbox_head.forward(feats)
                self._flatten_bbox_outputs(bbox, outputs)

        return outputs

    def _flatten_bbox_outputs(self, bbox, outputs):
        head_output_types = ["cls_score", "bbox_pred", "dir_cls_pred", "attr_pred", "centerness"]
        for head_idx, head_type in enumerate(head_output_types):
            if head_type == "attr_pred" and (
                    not hasattr(self.bbox_head, "pred_attrs") or not self.bbox_head.pred_attrs):
                continue
            for fpn_idx, tensor in enumerate(bbox[head_idx]):
                outputs[f"{head_type}_fpn{fpn_idx}"] = tensor

    def post_process(self, output, img_metas):
        for k in output.keys():
            if output[k] is not None:
                output[k] = output[k].detach().cpu().numpy()
        proposal_indices = output["proposal_indices"]
        if proposal_indices is not None:
            if "cls_score" in output:
                scores = output["cls_score"]
            else:
                pn = proposal_indices[:, 0]
                pc = proposal_indices[:, 1]
                ph = proposal_indices[:, 2]
                pw = proposal_indices[:, 3]
                scores = output["proposal_heatmap"][pn, pc, ph, pw]
        else:
            scores = None
        preds = self.post_processor(proposal_indices, scores, output)

        ret = []
        for i, meta in enumerate(img_metas):
            sub_img_name = meta["sub_img_name"]
            img_prefix = meta["img_prefix"]
            shape = meta["img_shape"]
            scale = meta["down_scale"]
            roi = meta["roi"]
            bk_roi = meta["bk_roi"]
            scene = meta["scene"]
            camera_index = meta["camera_index"]
            m = meta["pers_trans_m"]

            ret.append(dict(gt=[], pred=[]))
            for j, label in enumerate(["laneline", "roadside"]):
                gts = img_metas[i].get(label, {})
                if label == "laneline" and len(img_metas[i].get("break_points", [])) > 0:
                    gts["break_points"] = img_metas[i].get("break_points", [])
                gts = self.post_processor.fmt_gt(gts, roi, bk_roi, shape[1],
                                                 shape[0], label, scene,
                                                 camera_index)
                for _ in gts:
                    _["image_path"] = sub_img_name
                    _["img_prefix"] = img_prefix
                ret[-1]["gt"].extend(gts)

                dts = [
                    _ for _ in preds
                    if _["image_id"] == i and _["label_id"] == j
                ]

                dts = self.post_processor.fmt_pred(dts, roi, bk_roi, shape[1],
                                                   shape[0], label, scene,
                                                   camera_index, scale)
                if m != 0:  # ==0
                    for dt in dts:
                        dt['key_points']['points'] = back_trans_pts(dt['key_points']['points'], m[1])
                for _ in dts:
                    _["image_path"] = sub_img_name
                    _["img_prefix"] = img_prefix + '/filename/'
                ret[-1]["pred"].extend(dts)
        return ret


def unpack_gt_instances(batch_data_samples: SampleList, det_head="tlr") -> tuple:
    """Unpack ``gt_instances``, ``gt_instances_ignore`` and ``img_metas`` based
    on ``batch_data_samples``

    Args:
        batch_data_samples (List[:obj:`DetDataSample`]): The Data
            Samples. It usually includes information such as
            `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.

    Returns:
        tuple:

            - batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            - batch_gt_instances_ignore (list[:obj:`InstanceData`]):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.
            - batch_img_metas (list[dict]): Meta information of each image,
                e.g., image size, scaling factor, etc.
    """
    batch_gt_instances = []
    batch_gt_instances_ignore = []
    batch_img_metas = []
    for data_sample in batch_data_samples:

        batch_img_metas.append(data_sample.metainfo)
        if det_head == 'tlr':
            batch_gt_instances.append(data_sample.tlr_gt_instances)
        else:
            batch_gt_instances.append(data_sample.gt_instances)
        if 'ignored_instances' in data_sample:
            batch_gt_instances_ignore.append(data_sample.ignored_instances)
        else:
            batch_gt_instances_ignore.append(None)
    return batch_gt_instances, batch_gt_instances_ignore, batch_img_metas


def back_trans_pts(pts, m):
    pts = np.array([[pt['x'] for pt in pts], [pt['y'] for pt in pts]])

    dst = np.zeros([pts.shape[1], 2])
    _ = np.zeros([pts.shape[1], 2])
    _[:, 0] = pts[0]
    _[:, 1] = pts[1]
    for i in range(dst.shape[0]):
        dst[i, 0] = (m[0, 0] * _[i, 0] + m[0, 1] * _[i, 1] + m[0, 2]) / (
                    m[2, 0] * _[i, 0] + m[2, 1] * _[i, 1] + m[2, 2])
        dst[i, 1] = (m[1, 0] * _[i, 0] + m[1, 1] * _[i, 1] + m[1, 2]) / (
                    m[2, 0] * _[i, 0] + m[2, 1] * _[i, 1] + m[2, 2])
    dst_ = [dict(x=pt[0], y=pt[1]) for pt in dst]

    return dst_