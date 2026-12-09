import ipdb
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from einops import rearrange

from mmdet3d.registry import MODELS
# from pillar.models import MODELS
from .condlaneloss import CondLaneLoss, Hsigmoid, GroupFocalCrossLoss, FocalBCEWithLogitsLoss


def attr_rank_loss(X, Y):
    X = rearrange(X, "n c h w -> n h w c")
    Y = rearrange(Y, "n 1 h w -> n h w")
    C = X.shape[-1]
    M = (Y > 0) & (Y < C)
    if not M.any():     # background
        return torch.tensor(0).float().cuda()
    X = X[M]
    Y = Y[M]
    Z = F.softmax(X, -1)
    S = torch.gather(Z, -1, Y[:, None])
    L = (1 - S).clamp(min=0)
    return L.mean()


def mask_rank_loss(X, Y, act, k=3, w=1.0):
    M = Y.bool()
    if not M.any():
        return torch.tensor(0).float().cuda()
    if k is not None:
        if isinstance(k, int):
            padding = k // 2
        elif isinstance(k, (list, tuple)) and len(k) == 2:
            padding = (k[0] // 2, k[1] // 2)
        else:
            raise NotImplementedError
        X = F.max_pool2d(X, k, 1, padding)
    X = act(X)
    L = (1 - X[M]).clamp(min=0).mean() + w * X[~M].clamp(min=0).mean()
    return L


def smooth_l1_loss(diff, beta=1. / 9):
    cond = diff < beta
    loss = torch.where(
        cond, 0.5 * (diff ** 2) / beta, diff - 0.5 * beta
    )
    return loss


def mask_reduce(losses, masks):
    if torch.is_tensor(masks):
        masks = [masks]
    if losses.ndim == 3:
        losses = losses[:, None, :, :]
    losses = rearrange(losses, "n c h w -> n h w c")
    N, H, W, C = losses.shape
    with torch.no_grad():
        for i, mask in enumerate(masks):
            mask = mask.bool()
            if mask.ndim == 3:
                mask = mask[:, None, :, :]
            if mask.shape[1] == 1:
                mask = mask.repeat([1, C, 1, 1])
            mask = rearrange(mask, "n c h w -> n h w c", n=N, h=H, w=W, c=C)
            masks[i] = mask
        # L masks -> 2^L masks
        pos_masks = torch.stack(masks)
        neg_masks = ~pos_masks
        masks = torch.stack([neg_masks, pos_masks], 1)
        L = masks.shape[0]
        idx = list(range(L))
    new_losses = []
    for i in range(2**L):
        bit = list(map(int, bin(i)[2:].zfill(L)))
        mask = torch.all(masks[idx, bit], 0)
        if mask.any():
            loss = losses[mask].mean()
        else:
            loss = torch.tensor(0).float().cuda()
        new_losses.append(loss)
    return new_losses


class FocalHBCELoss(nn.BCELoss):

    def __init__(
        self,
        gamma=2,
        weight=None,
        size_average=None,
        reduce=None,
        reduction: str = "mean",
        act='sigmoid'   # sigmoid / Hsigmoid
    ) -> None:
        super().__init__(weight, size_average, reduce, reduction="none")
        self.reduction_ = reduction
        self.gamma = gamma
        self.act = act

    def forward(self, input_, target, bg_weight=None, hd_weight=1, hd_masks=None):
        if self.act == 'sigmoid':
            cross_entropy = super().forward(input_, target.float())
            p = input_.sigmoid().clamp(min=1e-4, max=1 - 1e-4)
            input_prob = torch.where(target, p, 1 - p)
            loss = torch.pow(1 - input_prob, self.gamma) * cross_entropy
        elif self.act == 'Hsigmoid':
            p = Hsigmoid(input_)
            p = p.clamp(min=1e-4, max=1 - 1e-4)
            cross_entropy = super().forward(p, target.float())
            input_prob = torch.where(target, p, 1 - p)
            loss = torch.pow(1 - input_prob, self.gamma) * cross_entropy
        else:
            raise NotImplementedError
        if hd_masks is None:
            loss = loss * hd_weight
        if bg_weight is None:
            if self.reduction_ in ["sum", "mean"]:
                loss = loss.sum()
                if self.reduction_ == "mean":
                    loss = loss / (target.sum() + 1)
                return {'mask_loss': loss}
        else:
            mask_loss_dict = {}
            for i, bg_w in enumerate(bg_weight):    # lane or side
                loss_i = loss[:, i, ...]
                target_i = target[:, i, ...]
                key = 'laneline' if i == 0 else 'roadside'
                if bg_w > 0:
                    fg_mask = target_i > 0
                    if hd_masks is not None:
                        loss_neg_easy, loss_neg_hard, loss_pos_easy, loss_pos_hard = mask_reduce(loss_i, [fg_mask, hd_masks[:, i]])
                        mask_loss_dict.update({
                            f'{key}_mask_loss_pos_easy': loss_pos_easy,
                            f'{key}_mask_loss_pos_hard': loss_pos_hard,
                            f'{key}_mask_loss_neg_easy': loss_neg_easy * bg_w,
                            f'{key}_mask_loss_neg_hard': loss_neg_hard
                        })
                    else:
                        loss_neg, loss_pos = mask_reduce(loss_i, [fg_mask])
                        mask_loss_dict.update({
                            f'{key}_mask_loss_pos': loss_pos,
                            f'{key}_mask_loss_neg': loss_neg * bg_w
                        })
                else:
                    if hd_masks is not None:
                        loss_easy, loss_hard = mask_reduce(loss_i, [hd_masks[:, i]])
                        mask_loss_dict.update({
                            f'{key}_mask_loss_easy': loss_easy,
                            f'{key}_mask_loss_hard': loss_hard
                        })

                    else:
                        if self.reduction_ in ["sum", "mean"]:
                            loss_i = loss_i.sum()
                            if self.reduction_ == "mean":
                                loss_i = loss_i / (target_i.sum() + 1)
                            mask_loss_dict.update({
                                f'{key}_mask_loss': loss_i
                            })
            return mask_loss_dict


@MODELS.register_module()
class FieldLaneLoss(CondLaneLoss):

    def __init__(
        self,
        weights,
        laneline_indices={},
        roadside_indices={},
        gt_indices={},
        property_group=[13, 6, 6],
        ignore_index=255,
        alone_ms=False,
        split_lane_side=False,
    ):
        self.view_distance = weights.pop("view_distance", 1)
        self.inv_view_distance = weights.pop("inv_view_distance", 0)
        self.smooth_weight = weights.pop("smooth_weight", 0.0)
        self.len_weight = weights.get("len_loss_weight", 1.0)
        self.field_weight = weights.get("field_loss_weight", 1.0)
        self.view_weight = weights.get("view_loss_weight", 1.0)
        self.st_off_weight = weights.get("st_off_weight", 64)
        self.num_ref_point = weights.get("num_ref_point", 1)
        self.length_scale = weights.get("length_scale", 10)     # None: ReLU6 / 6;  constant;
        self.field_scale = weights.get("field_scale", None)
        self.reg_smooth_l1 = weights.get("reg_smooth_l1", False)

        # balance weight
        self.mask_bg_weight = weights.get("mask_bg_weight", None)  # for lane & roadside
        if not isinstance(self.mask_bg_weight, list):
            self.mask_bg_weight = [self.mask_bg_weight] * 2
        self.mask_hd_weight = weights.get("mask_hd_weight", [1.0, 1.0])
        if not isinstance(self.mask_hd_weight, list):
            self.mask_hd_weight = [self.mask_hd_weight] * 2
        self.mask_hd_th = weights.get("mask_hd_th", [-1, -1])
        if not isinstance(self.mask_hd_th, list):
            self.mask_hd_th = [self.mask_hd_th] * 2
        self.length_bg_weight = weights.get("length_bg_weight", [-1, -1])
        if not isinstance(self.length_bg_weight, list):
            self.length_bg_weight = [self.length_bg_weight] * 2
        self.field_bg_weight = weights.get("field_bg_weight", [-1, -1])
        if not isinstance(self.field_bg_weight, list):
            self.field_bg_weight = [self.field_bg_weight] * 2
        self.attr_bg_weight = weights.get("attr_bg_weight", -1)

        super().__init__(weights, property_group, ignore_index)
        if len(laneline_indices) <= 0:
            laneline_indices = dict(
                length=(27, 28),
                field=(29, 30),
                offset=(30, 31),
            )
        self.laneline_indices = laneline_indices
        if len(roadside_indices) <= 0:
            roadside_indices = dict(
                length=(28, 29),
                field=(31, 32),
                offset=(32, 33),
            )
        self.roadside_indices = roadside_indices
        if len(gt_indices) <= 0:
            gt_indices = dict(
                offset=(0, 1),
                field=(1, 2),
                length=(2, 3),
                weight=(3, 4),
            )
        self.gt_indices = gt_indices
        self.split_lane_side = split_lane_side
        self.alone_ms = alone_ms
        attr_weights = [
            weights.pop("lane_type_weight", None),
            weights.pop("lane_color_weight", None),
            weights.pop("roadside_weight", None),
        ]
        if self.alone_ms:
            assert len(property_group) == 4, "merge&split should be an alone dimension."
            attr_weights.append(weights.pop("lane_ms_weight", attr_weights[0]))
        self.crit_ce_attrs = GroupFocalCrossLoss(
            groups=property_group,
            weights=attr_weights,
            ignore_index=ignore_index,
        )

        self.crit_au_mask_bce = FocalHBCELoss(act=self.maskAct)

        self.rank_lane_type_weight = weights.get("rank_lane_type_weight", 0)
        self.rank_lane_color_weight = weights.get("rank_lane_color_weight", 0)
        self.rank_side_type_weight = weights.get("rank_side_type_weight", 0)
        self.rank_lane_mask_weight = weights.get("rank_lane_mask_weight", 0)
        self.rank_side_mask_weight = weights.get("rank_side_mask_weight", 0)
        self.rank_lane_mask_kernel = weights.get("rank_lane_mask_kernel", None)
        self.rank_side_mask_kernel = weights.get("rank_side_mask_kernel", None)
    def save_mask(self, mask, gt=False):
        import cv2
        import numpy as np

        # Move to CPU and convert to numpy
        mask = mask.cpu().detach().numpy()
        
        # Get the first channel of the first batch item
        mask = mask[0, 0]
        
        if not gt:
            # For prediction mask, apply sigmoid if it has negative values
            # This ensures values are in 0-1 range
            # if np.any(mask < 0) or np.any(mask > 1):
            #     mask = 1 / (1 + np.exp(-mask))  # sigmoid
            mask = (mask - mask.min()) / (mask.max() - mask.min()) #min-max
        
        # Scale to 0-255 range for visualization
        mask = (mask * 255).astype(np.uint8)
        
        # Apply colormap for better visualization
        mask_colored = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
        
        # Save both raw mask and colored version
        if gt:
            cv2.imwrite("/home/owais.tahir/collectbilateral_gt_mask_foo.png", mask)
            #cv2.imwrite("/home/owais.tahir/new_gt_mask_colored.png", mask_colored)
            ##print(f"GT mask saved: range=[{mask.min()}, {mask.max()}]")
        else:
            cv2.imwrite("/home/owais.tahir/new_pred_mask.png", mask)
            #cv2.imwrite("/home/owais.tahir/new_pred_mask_colored.png", mask_colored)
            ##print(f"Pred mask saved: range=[{mask.min()}, {mask.max()}]")


    def parse_indices(self, tensor, indices, dim=1):
        ret = {}
        for k, start in indices.items():
            if isinstance(start, (list, tuple)):
                start, stop = start
            else:
                stop = start + 1
            if start >= tensor.shape[dim]:
                continue
            index = torch.arange(start, stop).to(tensor.device)
            ret[k] = torch.index_select(tensor, dim, index)
        return ret

    def remap_property_ms(self, line_type_map):
        n, c, h, w = line_type_map.shape
        if c == 13:      # pred
            line_ms_map = torch.zeros((n, 3, h, w),
                                      dtype=line_type_map.dtype,
                                      device=line_type_map.device)
            line_ms_map[:, 1:, ...] = line_type_map[:, 5:7, ...]
            line_type_map = torch.cat([line_type_map[:, :5, ...], line_type_map[:, 7:, ...]], dim=1)
        else:   # gt
            line_ms_map = torch.zeros_like(line_type_map)
            split_index = line_type_map == 5
            merge_index = line_type_map == 6
            line_ms_map[split_index] = 1
            line_ms_map[merge_index] = 2
            line_type_map[split_index | merge_index] = 2
            line_type_map[(line_type_map > 6) & (line_type_map < 13)] -= 2
            ignore_index = line_type_map >= 13
            line_ms_map[ignore_index] = line_type_map[ignore_index]
        return line_type_map, line_ms_map

    def loss_field_reg(self, preds, gts, idx):
        ret = {
            "len_loss": torch.tensor(0).float().cuda(),
            "field_loss": torch.tensor(0).float().cuda()
        }
        if self.view_distance > 1:
            ret["view_loss"] = torch.tensor(0).float().cuda()
        if self.smooth_weight > 0:
            ret["smooth_loss"] = torch.tensor(0).float().cuda()
        if self.inv_view_distance > 0:
            ret["inv_len_loss"] = torch.tensor(0).float().cuda()
            ret["inv_field_loss"] = torch.tensor(0).float().cuda()

        gt_mask = gts["gt_mask"]
        pos_index = gt_mask > 0
        if not pos_index.any():
            return ret
        pos_index = pos_index.squeeze(1)
        H, W = pos_index.shape[-2:]

        # len loss: l1 loss todo: enlarge len loss
        if preds["length"] is not None:
            len_weight = gts["length_weight"]
            if self.length_scale is None:
                len_pred = preds["length"].sigmoid()
                len_gt = gts["length"] / H
            elif self.length_scale > 0:
               len_pred = preds["length"]
               len_gt = gts["length"] / (H / self.length_scale)
            else:
                len_pred = Hsigmoid(preds["length"])
                len_gt = gts["length"] / H
            len_loss = torch.abs(len_pred - len_gt)
            if self.reg_smooth_l1:
                beta = np.clip(0.01 * self.length_scale, 0.05, 0.1) if self.length_scale is not None else 0.05
                len_loss = smooth_l1_loss(len_loss, beta=beta)
            if self.length_bg_weight[idx] > 0:
                len_loss = len_loss.permute(0, 2, 3, 1)
                len_weight = len_weight.permute(0, 2, 3, 1)
                len_loss_pos = (len_loss * len_weight)[pos_index].mean()
                len_loss_neg = (len_loss * len_weight)[~pos_index].mean()
                len_loss = len_loss_pos + len_loss_neg * self.length_bg_weight[idx]
            else:
                len_loss = (len_loss * len_weight).sum() / ((gt_mask * len_weight).sum() + 1)   # todo: mean?
            ret["len_loss"] = len_loss * self.len_weight

        # field loss: l1 loss
        field_weight = gts["field_weight"]
        field_preds = preds["field"]
        field_gts = gts["field"]
        if self.field_scale is not None:
            field_gts = field_gts / (W / self.field_scale)
        if preds["offset"] is not None:
            field_weight = torch.cat([gts["offset_weight"], field_weight], 1)
            field_preds = torch.cat([preds["offset"], field_preds], 1)
            offset_gt = gts["offset"]
            if self.field_scale is not None:
                offset_gt = offset_gt / (W / self.field_scale)
            field_gts = torch.cat([offset_gt, field_gts], 1)
        field_loss = torch.abs(field_preds - field_gts)
        if self.reg_smooth_l1:
            beta = 1.0 / (W / self.field_scale) if self.field_scale is not None else 0.1
            field_loss = smooth_l1_loss(field_loss, beta=beta)
        if self.field_bg_weight[idx] > 0:
            field_loss = field_loss.permute(0, 2, 3, 1)
            field_weight = field_weight.permute(0, 2, 3, 1)
            field_loss_pos = (field_loss * field_weight)[pos_index].mean()
            field_loss_neg = (field_loss * field_weight)[~pos_index].mean()
            field_loss = field_loss_pos + field_loss_neg * self.field_bg_weight[idx]
        else:
            field_loss = (field_loss * field_weight).sum() / (field_weight.sum() + 1)   # todo: mean?
        ret["field_loss"] = field_loss * self.field_weight

        # view loss: l1 loss todo: merge into field loss
        if self.view_distance > 1:
            view_pred = preds.get("view", None)
            view_gt = gts.get("view", None)
            view_weight = gts.get("view_weight", None)
            if view_pred is not None and view_gt is not None and view_weight is not None:
                if self.field_scale is not None:
                    view_gt = view_gt / (W / self.field_scale)
                if view_weight.any():
                    view_loss = torch.abs(view_pred - view_gt)
                    if self.reg_smooth_l1:
                        beta = 1.0 / (W / self.field_scale) if self.field_scale is not None else 0.1
                        view_loss = smooth_l1_loss(view_loss, beta=beta)
                    if self.field_bg_weight[idx] > 0:
                        view_loss = view_loss.permute(0, 2, 3, 1)
                        view_weight = view_weight.permute(0, 2, 3, 1)
                        view_loss_pos = (view_loss * view_weight)[pos_index].mean()
                        view_loss_neg = (view_loss * view_weight)[~pos_index].mean()
                        view_loss = view_loss_pos + view_loss_neg * self.field_bg_weight[idx]
                    else:
                        view_loss = (view_loss * view_weight).sum() / (view_weight.sum() + 1)  # todo: mean?
                    ret["view_loss"] = view_loss * self.view_weight

        if self.smooth_weight > 0:
            smooth_loss = (field_preds * field_weight)**2
            smooth_loss = smooth_loss.sum() / field_weight.sum()
            ret["smooth_loss"] = smooth_loss * self.smooth_weight

        if self.inv_view_distance > 0:
            inv_field_weight = gts.get("inv_field_weight", None)
            if inv_field_weight is not None and inv_field_weight[:, :1].any():
                inv_length_gt = gts.get("inv_length", None)
                inv_length = preds.get("inv_length", None)

                # inv length loss: l1 loss
                if inv_length_gt is not None and inv_length is not None:
                    inv_len_weight = gts.get("inv_length_weight")
                    if self.length_scale is None:
                        inv_len_pred = inv_length.sigmoid()
                        inv_len_gt = inv_length_gt / H
                    elif self.length_scale > 0:
                        inv_len_pred = inv_length
                        inv_len_gt = inv_length_gt / (H / self.length_scale)
                    else:
                        inv_len_pred = Hsigmoid(inv_length)
                        inv_len_gt = inv_length_gt / H
                    inv_len_loss = torch.abs(inv_len_pred - inv_len_gt)
                    if self.reg_smooth_l1:
                        beta = np.clip(0.01 * self.length_scale, 0.05, 0.1) if self.length_scale is not None else 0.05
                        inv_len_loss = smooth_l1_loss(inv_len_loss, beta=beta)
                    if self.length_bg_weight[idx] > 0:
                        inv_len_loss = inv_len_loss.permute(0, 2, 3, 1)
                        inv_len_weight = inv_len_weight.permute(0, 2, 3, 1)
                        inv_len_loss_pos = (inv_len_loss * inv_len_weight)[pos_index].mean()
                        inv_len_loss_neg = (inv_len_loss * inv_len_weight)[~pos_index].mean()
                        inv_len_loss = inv_len_loss_pos + inv_len_loss_neg * self.length_bg_weight[idx]
                    else:
                        inv_len_loss = (inv_len_loss * inv_len_weight).sum() / ((gt_mask * inv_len_weight).sum() + 1)   # todo: mean?
                    ret["inv_len_loss"] = inv_len_loss * self.len_weight

                # inv vector field loss: l1 loss
                inv_vector_field_gt = gts.get("inv_vector_field", None)
                inv_vector_field = preds.get("inv_vector_field", None)
                if self.field_scale is not None:
                    inv_vector_field_gt = inv_vector_field_gt / (
                        W / self.field_scale)
                    inv_vector_field = inv_vector_field / (W /
                                                           self.field_scale)
                if inv_vector_field_gt is not None and inv_vector_field is not None:
                    inv_field_loss = torch.abs(inv_vector_field - inv_vector_field_gt)
                    if self.reg_smooth_l1:
                        beta = 1.0 / (W / self.field_scale) if self.field_scale is not None else 0.1
                        inv_field_loss = smooth_l1_loss(inv_field_loss, beta=beta)
                    if self.field_bg_weight[idx] > 0:
                        inv_field_loss = inv_field_loss.permute(0, 2, 3, 1)
                        inv_field_weight = inv_field_weight.permute(0, 2, 3, 1)
                        inv_field_loss_pos = (inv_field_loss * inv_field_weight)[pos_index].mean()
                        inv_field_loss_neg = (inv_field_loss * inv_field_weight)[~pos_index].mean()
                        inv_field_loss = inv_field_loss_pos + inv_field_loss_neg * self.field_bg_weight[idx]
                    else:
                        inv_field_loss = (inv_field_loss * inv_field_weight).sum() / (inv_field_weight.sum() + 1)   # todo: mean?
                    ret["inv_field_loss"] = inv_field_loss * self.field_weight
        return ret

    def loss_mask_cls(self, aux_mask, lane_gt, side_gt, lane_valid, side_valid):
        if isinstance(aux_mask, dict):
            line_mask = aux_mask['line_mask'][:, :2]
        else:
            line_mask = aux_mask[:, :2]
        if self.split_lane_side:
            lane_mask = line_mask[:, :1]
            side_mask = line_mask[:, 1:]
            if lane_valid.any():
                laneline_mask_loss = self.crit_au_mask_bce(lane_mask, lane_gt["gt_mask"].bool(),
                                                           self.mask_bg_weight[:1])
                laneline_mask_loss = laneline_mask_loss * self.aux_weight[0]
            else:
                laneline_mask_loss = torch.tensor(0).float().cuda()
            if side_valid.any():
                roadside_mask_loss = self.crit_au_mask_bce(side_mask, side_gt["gt_mask"].bool(),
                                                           self.mask_bg_weight[1:])
                roadside_mask_loss = roadside_mask_loss * self.aux_weight[0]
            else:
                roadside_mask_loss = torch.tensor(0).float().cuda()

            mask_loss = {
                "laneline_mask_loss": laneline_mask_loss,
                "roadside_mask_loss": roadside_mask_loss
            }
        else:
            line_mask_target = torch.cat(
                [lane_gt["gt_mask"], side_gt["gt_mask"]], dim=1).bool()
            # save masks for visualization (debug)
            # self.save_mask(line_mask, gt=False) #only for debug purposes
            # self.save_mask(line_mask_target, gt=True) #only for debug purposes
            line_mask_loss = self.crit_au_mask_bce(line_mask, line_mask_target,
                                                   self.mask_bg_weight)
            # Apply aux_weight to each loss in the dictionary
            mask_loss = {}
            for key, value in line_mask_loss.items():
                mask_loss[key] = value * self.aux_weight[0]
        return mask_loss

    def init_field_loss(self):
        ret = {
            "len_loss": torch.tensor(0).float().cuda(),
            "field_loss": torch.tensor(0).float().cuda()
        }
        if self.view_distance > 1:
            ret["view_loss"] = torch.tensor(0).float().cuda()
        if self.smooth_weight > 0:
            ret["smooth_loss"] = torch.tensor(0).float().cuda()
        if self.inv_view_distance > 0:
            ret["inv_len_loss"] = torch.tensor(0).float().cuda()
            ret["inv_field_loss"] = torch.tensor(0).float().cuda()
        return ret

    def forward(self, output, meta, **kwargs):
        aux_mask = output["aux_mask"]
        # laneline_valid = torch.ones(2, dtype=torch.bool)
        # roadside_valid = torch.ones(2, dtype=torch.bool)
        laneline_valid = ~kwargs["ignore_laneline"]
        roadside_valid = ~kwargs["ignore_roadside"]
        losses = {}

        if "proposal_heatmap" in output.keys():
            # heatmap loss：focal loss
            laneline_gt_hm = kwargs["laneline_gt_hm"]
            roadside_gt_hm = kwargs["roadside_gt_hm"]

            laneline_hm_pred = output["proposal_heatmap"]
            # print(f"="*64)
            # print(f"roadside_valid.shape: {roadside_valid.shape}" if type(roadside_valid) is torch.Tensor else None)
            # print(f"roadside_valid value: {roadside_valid}" if type(roadside_valid) is int else None)
            # print(f"type(roadside_valid): {type(roadside_valid)}")
            # print(f"="*64)
            laneline_hm_loss, laneline_info = self.loss_headmap(
                laneline_hm_pred[:, :1, :, :],
                laneline_gt_hm,
                laneline_valid,
            )
            if laneline_hm_loss is not None:
                losses["laneline_hm_loss"] = laneline_hm_loss
            else:
                losses["laneline_hm_loss"] = torch.tensor(0).float().cuda()
            if laneline_info is not None:
                pass
                # self.logger.info("laneline pred/gt: %d/%d" % laneline_info)

            roadside_hm_loss, roadside_info = self.loss_headmap(
                laneline_hm_pred[:, 1:, :, :],
                roadside_gt_hm,
                roadside_valid,
            )
            if roadside_hm_loss is not None:
                losses["roadside_hm_loss"] = roadside_hm_loss
            else:
                losses["roadside_hm_loss"] = torch.tensor(0).float().cuda()
            if roadside_info is not None:
                pass
                # self.logger.info("roadside pred/gt: %d/%d" % roadside_info)

            # start offset loss: l1 loss todo: not norm?
            if "proposal_offset" in output.keys():
                laneline_offset_gt = kwargs["laneline_start_point_off"]
                roadside_offset_gt = kwargs["roadside_start_point_off"]

                proposal_offset_pred = output['proposal_offset']
                laneline_st_off_loss = proposal_offset_pred[
                    laneline_valid, :2].tanh(
                    ) - laneline_offset_gt[laneline_valid]
                laneline_gt_hm = laneline_gt_hm[laneline_valid]
                laneline_st_off_loss = torch.abs(laneline_st_off_loss *
                                                 laneline_gt_hm).sum() / (laneline_gt_hm.sum() + 1)
                if self.reg_smooth_l1:
                    laneline_st_off_loss = smooth_l1_loss(laneline_st_off_loss, beta=0.25)
                losses["laneline_st_off_loss"] = laneline_st_off_loss * self.st_off_weight

                roadside_st_off_loss = proposal_offset_pred[
                    roadside_valid,
                    2:4].tanh() - roadside_offset_gt[roadside_valid]
                roadside_gt_hm = roadside_gt_hm[roadside_valid]
                roadside_st_off_loss = torch.abs(roadside_st_off_loss *
                                                 roadside_gt_hm).sum() / (roadside_gt_hm.sum() + 1)
                if self.reg_smooth_l1:
                    roadside_st_off_loss = smooth_l1_loss(roadside_st_off_loss, beta=0.25)
                losses["roadside_st_off_loss"] = roadside_st_off_loss * self.st_off_weight

        gts_lane = kwargs["laneline_field"]
        gts_rs = kwargs["roadside_field"]

        # save mask visuals (for debug)
        # out_path = "/home/owais.tahir/temp_nuscenes_masks"
        # os.makedirs(out_path, exist_ok=True)
        # temp_gt_mask = gts_rs.get('gt_mask', '')
        # temp_gt_mask = temp_gt_mask.to('cpu').numpy()
        # for i in range(temp_gt_mask.shape[0]):
        #     temp_mask = temp_gt_mask[i, :, :, :] 
        #     temp_mask = temp_mask.squeeze()
        #     temp_mask = np.where(temp_mask>0, 255, 0).astype(np.uint8)
        #     import random
        #     filename = str(random.randint(0, 1000000000))+".png"
        #     success = cv2.imwrite(f"{out_path}/{filename}", temp_mask)
        #     if not success:
        #         print("not success")

        # mask loss
        mask_loss = self.loss_mask_cls(aux_mask, gts_lane, gts_rs, laneline_valid, roadside_valid)
        losses.update(mask_loss)

        # attr loss: focal loss
        line_type_mask = kwargs["laneline_attr"][:, 0:1, ...]
        line_color_mask = kwargs["laneline_attr"][:, 1:, ...]
        side_attr_mask = kwargs["roadside_attr"]
        line_ms_mask = torch.tensor([], device=line_type_mask.device)
        if self.alone_ms:
            line_type_mask, line_ms_mask = self.remap_property_ms(line_type_mask)
        stacked_masks = torch.cat([line_type_mask, line_color_mask, side_attr_mask, line_ms_mask], dim=1)
        if not isinstance(aux_mask, dict):
            line_type_pred = aux_mask[:, 2:15]
            line_color_pred = aux_mask[:, 15:21]
            side_type_pred = aux_mask[:, 21:27]
            line_ms_pred = torch.tensor([], device=line_type_pred.device)
            if self.alone_ms:
                line_type_pred, line_ms_pred = self.remap_property_ms(line_type_pred)
        else:
            line_type_pred = aux_mask["laneline_type"]
            line_color_pred = aux_mask["laneline_color"]
            side_type_pred = aux_mask["roadside_type"]
            line_ms_pred = aux_mask.get("laneline_ms", torch.tensor([], device=line_type_pred.device))
        attr_pred = torch.cat([line_type_pred, line_color_pred, side_type_pred, line_ms_pred], dim=1)

        attr_masks = [None] * len(self.property_group)
        if self.attr_bg_weight >= 0:
            H, W = attr_pred.shape[-2:]
            laneline_mask = kwargs["laneline_field"]["gt_mask"]
            laneline_mask = F.adaptive_max_pool2d(laneline_mask, (H, W))
            laneline_mask = laneline_mask.squeeze(1) > 0
            roadside_mask = kwargs["roadside_field"]["gt_mask"]
            roadside_mask = F.adaptive_max_pool2d(roadside_mask, (H, W))
            roadside_mask = roadside_mask.squeeze(1) > 0
            attr_masks = [laneline_mask, laneline_mask, roadside_mask]
            if self.alone_ms:
                attr_masks += [laneline_mask]
        loss_attrs = self.loss_attrs(attr_pred, stacked_masks, attr_masks, self.attr_bg_weight) #look here 1
        losses.update(loss_attrs)

        # length + vector + offset + view + smooth loss: l1 loss
        laneline_field_losses = self.init_field_loss()
        if laneline_valid.any():
            if isinstance(aux_mask, dict):
                field_preds = dict(
                    length=aux_mask["laneline_length"][laneline_valid] if "laneline_length" in aux_mask else None,
                    field=aux_mask["laneline_field"][laneline_valid] if "laneline_field" in aux_mask else None,
                    offset=aux_mask["laneline_offset"][laneline_valid] if "laneline_offset" in aux_mask else None,
                )
                if "laneline_view" in aux_mask:
                    field_preds["view"] = aux_mask["laneline_view"][laneline_valid]
                if 'laneline_inv_vector_field' in aux_mask:
                    field_preds['inv_vector_field'] = aux_mask[
                        'laneline_inv_vector_field'][laneline_valid]
                if 'laneline_inv_length' in aux_mask:
                    field_preds['inv_length'] = aux_mask[
                        'laneline_inv_length'][laneline_valid]
            else:
                field_preds = self.parse_indices(
                    aux_mask[laneline_valid],
                    self.laneline_indices,
                )
            valid_gts = {}
            for k in gts_lane:
                valid_gts[k] = gts_lane[k][laneline_valid]
            laneline_field_losses = self.loss_field_reg(field_preds, valid_gts, idx=0)
        for k, v in laneline_field_losses.items():
            losses[f"laneline_{k}"] = v

        roadside_field_losses = self.init_field_loss()
        if roadside_valid.any():
            if isinstance(aux_mask, dict):
                field_preds = dict(
                    length=aux_mask["roadside_length"][roadside_valid] if "roadside_length" in aux_mask else None,
                    field=aux_mask["roadside_field"][roadside_valid] if "roadside_field" in aux_mask else None,
                    offset=aux_mask["roadside_offset"][roadside_valid] if "roadside_offset" in aux_mask else None,
                )
                if "roadside_view" in aux_mask:
                    field_preds["view"] = aux_mask["roadside_view"][roadside_valid]
                if 'roadside_inv_vector_field' in aux_mask:
                    field_preds['inv_vector_field'] = aux_mask[
                        'roadside_inv_vector_field'][roadside_valid]
                if 'roadside_inv_length' in aux_mask:
                    field_preds['inv_length'] = aux_mask[
                        'roadside_inv_length'][roadside_valid]
            else:
                field_preds = self.parse_indices(
                    aux_mask[roadside_valid],
                    self.roadside_indices,
                )
            valid_gts = {}
            for k in gts_rs:
                valid_gts[k] = gts_rs[k][roadside_valid]
            roadside_field_losses = self.loss_field_reg(field_preds, valid_gts, idx=1)
        for k, v in roadside_field_losses.items():
            losses[f"roadside_{k}"] = v
        for k, v in losses.items():
            if torch.isinf(v).any() or torch.isnan(v).any():
                # self.logger.error(f"[inf/nan]{k}:{v.item()}")
                losses[k] = torch.tensor(0).float().cuda()

        return losses
