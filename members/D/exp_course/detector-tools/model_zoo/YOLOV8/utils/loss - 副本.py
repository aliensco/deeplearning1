# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import OKS_SIGMA
from .ops import crop_mask, xywh2xyxy, xyxy2xywh, nms
from .tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors

from .metrics import bbox_iou, probiou
from .tal import bbox2dist
###duan
import os
import cv2
import numpy as np
from . import ops  #duan
from .refine_utils import Vertebrae, IOU
from scipy.optimize import linear_sum_assignment as linear_assignment
from scipy.stats import entropy

class VarifocalLoss(nn.Module):
    """
    Varifocal loss by Zhang et al.

    https://arxiv.org/abs/2008.13367.
    """

    def __init__(self):
        """Initialize the VarifocalLoss class."""
        super().__init__()

    @staticmethod
    def forward(pred_score, gt_score, label, alpha=0.75, gamma=2.0):
        """Computes varfocal loss."""
        weight = alpha * pred_score.sigmoid().pow(gamma) * (1 - label) + gt_score * label
        with torch.cuda.amp.autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)
                .sum()
            )
        return loss


class FocalLoss(nn.Module):
    """Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)."""

    def __init__(self):
        """Initializer for FocalLoss class with no parameters."""
        super().__init__()

    @staticmethod
    def forward(pred, label, gamma=1.5, alpha=0.25):
        """Calculates and updates confusion matrix for object detection/classification tasks."""
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = pred.sigmoid()  # prob from logits
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
        modulating_factor = (1.0 - p_t) ** gamma
        loss *= modulating_factor
        if alpha > 0:
            alpha_factor = label * alpha + (1 - label) * (1 - alpha)
            loss *= alpha_factor
        return loss.mean(1).sum()


class BboxLoss(nn.Module):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max, use_dfl=False):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__()
        self.reg_max = reg_max
        self.use_dfl = use_dfl

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)  # [num_fg, 1]
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True) #[num_fg, 1 ]
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.use_dfl:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.reg_max + 1), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl

    @staticmethod
    def _df_loss(pred_dist, target):
        """
        Return sum of left and right DFL losses.

        Distribution Focal Loss (DFL) proposed in Generalized Focal Loss
        https://ieeexplore.ieee.org/document/9792391
        """
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max, use_dfl=False):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__(reg_max, use_dfl)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.use_dfl:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.reg_max)
            loss_dfl = self._df_loss(pred_dist[fg_mask].view(-1, self.reg_max + 1), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KeypointLoss(nn.Module):
    """Criterion class for computing training losses."""

    def __init__(self, sigmas) -> None:
        """Initialize the KeypointLoss class."""
        super().__init__()
        self.sigmas = sigmas

    def forward(self, pred_kpts, gt_kpts, kpt_mask, area):
        """Calculates keypoint loss factor and Euclidean distance loss for predicted and actual keypoints."""
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
        # e = d / (2 * (area * self.sigmas) ** 2 + 1e-9)  # from formula
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)  # from cocoeval
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes v8DetectionLoss with the model, defining model-related properties and BCE loss function."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(m.reg_max - 1, use_dfl=self.use_dfl).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 5, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 5, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds, batch):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)


class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes the v8SegmentationLoss class, taking a de-paralleled model as argument."""
        super().__init__(model)
        self.overlap = model.args.overlap_mask

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-seg.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            # Bbox loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.box  # seg gain
        loss[2] *= self.hyp.cls  # cls gain
        loss[3] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (n, H, W), where n is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (n, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (n, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (n,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).
            overlap (bool): Whether the masks in `masks` tensor overlap.

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes v8PoseLoss with model, sets keypoint variables and declares a keypoint loss instance."""
        super().__init__(model)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        #is_pose = self.kpt_shape == [17, 3]
        ###duan
        is_pose = self.kpt_shape == [6, 2]
        self.classes = model.names
        ###duan
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def __call__(self, preds, batch, epoch=0):
        """Calculate the total loss and detach it."""
        loss = torch.zeros(6, device=self.device)  # box, cls, dfl, kpt_location, kpt_visibility， ul  #duan20241228
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]  #feats is list, pred_kpts shape[4,12,8400]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )
        #pred_distri shape[4,64,8400], pred_scores shape[4,28,8400]
        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()   #[4,8400,28]
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()   #[4,8400,64]
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()       #[4,8400,12]

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)  #[8400,2], [8400,1]

        # Targets
        batch_size = pred_scores.shape[0]
        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)  #[num_targets, 6]
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])  #[4,8,5], 8是指单个切片中最大的目标数量，5是指每个目标包含的坐标信息和标签
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls[4,8,1], xyxy[4,8,4]
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor  #[4,8400,4]
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()   #[31,6,2] 金标准
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )
     
        #duan20241227 不确定性反馈损失
        if epoch > 1:     
            loss[5] = self.uncertainty_loss(batch, preds, reduction="sum")
            # loss[5] /= batch_size                             
        #duan-end

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[3] *= self.hyp.cls  # cls gain
        loss[4] *= self.hyp.dfl  # dfl gain
        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def uncertainty_loss(self, batch, preds, reduction="mean"):
        #算法思路。解决内存太小，批次不大，没法整体进行不确定性的问题，改成按照切片进行不确定性反馈训练。
        #1、计算不确定性的时候，用金标准的特征结果作为聚合0维度结果，然后聚合N阶邻居；
        #2、如果能匹配上金标准，降低不确定性分数，如果不能匹配金标准（假正例、假负例的情况，加大不确定性分数）
        
        uncertainty_loss = 0
        # preds_nms, features = nms(preds,
        #                         self.hyp.conf,
        #                         self.hyp.iou,
        #                         agnostic=self.hyp.agnostic_nms,
        #                         max_det=self.hyp.max_det,
        #                         classes=self.hyp.classes,
        #                         nc=self.nc)
        #202501071955
        # def nms(
        #     prediction,
        #     conf_thres=0.25,
        #     iou_thres=0.45,
        #     classes=None,
        #     agnostic=False,
        #     multi_label=False,
        #     labels=(),
        #     max_det=300,
        #     nc=0,  # number of classes (optional)
        #     max_time_img=0.05,
        #     max_nms=30000,
        #     max_wh=7680,
        #     in_place=True,
        #     rotated=False,
        # ):
        import torchvision
        conf_thres=self.hyp.conf
        iou_thres=self.hyp.iou
        agnostic=self.hyp.agnostic_nms
        max_det=self.hyp.max_det
        max_wh=7680

        feats, _ = preds if isinstance(preds[0], list) else preds[1]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device) * self.stride[0]  # image size (h,w)

        prediction = preds[0] if isinstance(preds, (list, tuple)) else preds # select only inference output #[4,44,8400]

        bs = prediction.shape[0]  # batch size,4
        nc = self.nc or (prediction.shape[1] - 4)  # number of classes,28
        nm = prediction.shape[1] - nc - 4  # number of masks,12
        mi = 4 + nc  # mask start index,32
        cls_sigmoid = prediction[:, 4:mi].sigmoid()   ###duan
        mask = cls_sigmoid.amax(1) > conf_thres  # conf_thres， candidates  [bs, 8400]
        fg_mask = torch.zeros_like(mask)
        prediction = prediction.transpose(-1, -2)  # shape(4,44,8400) to shape(4,8400,44)
        prediction[..., :4] = xywh2xyxy(prediction[..., :4])  # xywh to xyxy

        for xi, x in enumerate(prediction):  # image index, image inference
            #x.shape(8400,44)
            mask_xi = mask[xi]
            indices = mask_xi.nonzero()
            value = x[mask_xi]  #confidence  选择出分数超过阈值的点，shape(?, 44), 这一步筛选只能作为临时过渡

            if not value.shape[0]:
                continue

            # Detections matrix nx6 (xyxy, conf, cls)
            box, feature, keypoint = value.split((4, nc, nm), 1)
            cls = feature.sigmoid()    #shape(?, 28)
            scores, j = cls.max(1, keepdim=True)  # shape(?, 1)， j就是标签

            # Batched NMS
            c = j * (0 if agnostic else max_wh)  # classes

            boxes = box + c  # boxes (offset by class)            
            i = torchvision.ops.nms(boxes, scores[:,0], iou_thres)  # NMS           
            i = i[:max_det]  # limit detections
            indice = indices[i].squeeze()
            fg_mask[xi, indice] = True
        
        # preds_mask = prediction[fg_mask]   # shape(?, 44)  44=4+28+12 
        #end202501071955

        #duan20250108
        batch_idx = batch["batch_idx"].view(-1, 1).to(self.device)
        for bi in range(bs):
            golds_bi = []
            ind_mask = (batch_idx==bi).squeeze()
            gold_bboxes = batch["bboxes"][ind_mask]
            gold_bboxes *= imgsz.to(gold_bboxes.device)
            gold_keypoints = batch["keypoints"][ind_mask]
            gold_keypoints[:, :2] *= imgsz.to(gold_keypoints.device)
            gold_labels = batch["cls"][ind_mask]
            # golds = {"bboxes": gold_bboxes, 
            #          "keypoints": gold_keypoints, 
            #          "labels": gold_labels, }
            for label, kpt in zip(gold_labels, gold_keypoints):
                golds_bi.append({"keypoint": kpt, 
                                "label": label, })
            # golds_bi.sort(key=lambda vb: vb.centroid[1], reverse=True)

            preds_bi = [] 
            preds_mask = prediction[bi][fg_mask[bi]]   # shape(?, 44)  44=4+28+12 
            if len(preds_mask):    
                pred_bboxes, pred_features, pred_keypoints = preds_mask.split((4, nc, nm), -1) 
                pred_scores, pred_labels = pred_features.sigmoid().max(1)  
                pred_kpts = pred_keypoints.view(len(preds_mask), *self.kpt_shape)        

                for label, kpt, feat in zip(pred_labels, pred_kpts, pred_features):
                    preds_bi.append({"keypoint": kpt, 
                            "label": label,                            
                            "feature": feat,})
            #     targets.sort(key=lambda vb: vb.centroid[1], reverse=True)
            for g in golds_bi:
                for p in preds_bi:
                    uncertainty_loss += abs(g["label"]-p["label"])
                    
            # uncertainty_loss += abs(golds_bi[0].label-preds_bi[0]["label"])  
        return uncertainty_loss
                    #将金标准和检测结果匹配起来
            # matched_list = []   #匹配关系记录
            # matched_targets = [] #汇总匹配结果
            # #通过匈牙利算法来匹配金标准和检测结果
            # cost_matrix = 1. - IOU(gold_bboxes, pred_bboxes, "iou", "xyxy")              #[num_golds, num_preds] 
            # cost_matrix[cost_matrix > 0.7] = 0.7 + 1e-5
            # bboxes1_indices, bboxes2_indices = linear_assignment(cost_matrix.numpy())            #用匈牙利算法计算出匹配的target
            
            # for p_i, (key,value) in enumerate(preds_bi.items()):                     
            #     if p_i not in bboxes2_indices:                           #如果有pred_target没有匹配上，则加进来
            #         matched_list.append([-1, p_i])
            #         matched_targets.append()
            # for row, col in zip(bboxes1_indices, bboxes2_indices):
            #     if cost_matrix[row, col] < cost_threshold:               #判断是否有效的配对
            #         matched_list[row][1] = col                           #如果匹配上了，则更新为pred_target
            #         matched_targets[row] = targets[col]
            #     else:
            #         matched_list.append([-1, col])                      #否则把pred_target给加入进来
            #         matched_targets.append(targets[col])        

            # sorted_id = sorted(range(len(matched_targets)), key=lambda i: matched_targets[i].centroid[1], reverse=True)                          
            # matched_targets.sort(key=lambda vb: vb.centroid[1], reverse=True)             #按照y坐标排序，从下到上            
            # matched_list = torch.tensor(matched_list)
            # matched_list = matched_list[sorted_id] 
            # feature_names = ["vcds_2", "angles_2", "classes_2"]       

            # gold_bboxes = []    
            # gold_features = {}  #记录金标准特征数据
            # for key in feature_names:
            #     gold_features[key] = []
            
            # for i, vb in enumerate(golds):
            #     gold_bboxes.append(vb.bbox.reshape(-1, 4))            
            #     matched_list.append([i, -1])
            #     matched_targets.append(vb)
            #     #计算金标准特征
            #     key = "vcds_2"
            #     if key in feature_names:                
            #         vcds_down = torch.norm(torch.tensor(golds[i].centroid)-torch.tensor(golds[i-1].centroid)) if i>0 else torch.norm(torch.tensor(golds[i].centroid)-torch.tensor(golds[i+1].centroid))
            #         vcds_up = torch.norm(torch.tensor(golds[i].centroid)-torch.tensor(golds[i+1].centroid)) if i<len(golds)-1 else torch.norm(torch.tensor(golds[i].centroid)-torch.tensor(golds[i-1].centroid))
            #         vcds_down2up = torch.norm(torch.tensor(golds[i-1].centroid)-torch.tensor(golds[i+1].centroid)) if i>0 and i<len(golds)-1 else (vcds_down+vcds_up)
            #         gold_features[key].append((vcds_down+vcds_up+vcds_down2up)/4) 
            #     key = "angles_2"
            #     if key in feature_names:                
            #         angle0 = self.calculate_angle(torch.mean(golds[i].keypoints[[0,2], :], dim=0), torch.mean(golds[i].keypoints[[3,5], :], dim=0))    #计算椎体本身倾斜角
            #         angle1 = self.calculate_angle(golds[i].centroid, golds[i-1].centroid) if i>0 else self.calculate_angle(golds[i+1].centroid, golds[i].centroid)                      
            #         angle2 = self.calculate_angle(golds[i+1].centroid, golds[i].centroid) if i<len(golds)-1 else self.calculate_angle(golds[i].centroid, golds[i-1].centroid)
            #         gold_features[key].append(angle0+min(abs(angle0-angle1), abs(angle0-angle2)))
            #     key = "classes_2"
            #     if key in feature_names:                
            #         gold_features[key].append(golds[i].feature)

            # gold_bboxes = torch.cat(gold_bboxes, dim=0)
            
            # pred_bboxes = []
            # for vb in targets:
            #     pred_bboxes.append(vb.bbox.reshape(-1, 4))
            # pred_bboxes = torch.cat(pred_bboxes, dim=0)
            # #通过匈牙利算法来匹配金标准和检测结果
            # cost_matrix = 1. - IOU(gold_bboxes, pred_bboxes, "iou", "xyxy")              #[num_golds, num_preds] 
            # cost_matrix[cost_matrix > 0.7] = 0.7 + 1e-5
            # bboxes1_indices, bboxes2_indices = linear_assignment(cost_matrix.numpy())            #用匈牙利算法计算出匹配的target
            
            # for p_i, vb in enumerate(targets):                     
            #     if p_i not in bboxes2_indices:                           #如果有pred_target没有匹配上，则加进来
            #         matched_list.append([-1, p_i])
            #         matched_targets.append(vb)
            # for row, col in zip(bboxes1_indices, bboxes2_indices):
            #     if cost_matrix[row, col] < cost_threshold:               #判断是否有效的配对
            #         matched_list[row][1] = col                           #如果匹配上了，则更新为pred_target
            #         matched_targets[row] = targets[col]
            #     else:
            #         matched_list.append([-1, col])                      #否则把pred_target给加入进来
            #         matched_targets.append(targets[col])        

            # sorted_id = sorted(range(len(matched_targets)), key=lambda i: matched_targets[i].centroid[1], reverse=True)                          
            # matched_targets.sort(key=lambda vb: vb.centroid[1], reverse=True)             #按照y坐标排序，从下到上            
            # matched_list = torch.tensor(matched_list)
            # matched_list = matched_list[sorted_id] 
        
            # mask = matched_list>=0   #用mask    
            # mask = matched_list>=-1    #不用mask         
            # mask_one = mask.sum(-1)/2

        #         #预定义
        #         N = 3   #设定邻居数，表示聚合时用到的邻居数,自身设为0阶，N=3指上面3个，下面3个，前面3个，后面3个
        #         uncertainty_dict_2 = {}  #不确定性特征字典
        #         row = len(matched_targets)
        #         for i, mt in enumerate(matched_targets):     #每个匹配后的结果进行特征聚合            
        #             key = "vcds_2"                 #distance of vertebral centroid  
        #             if key in feature_names:                    
        #                 if key not in uncertainty_dict_2.keys():
        #                     uncertainty_dict_2[key] = torch.zeros((N+1, row))        #0维度实际距离, 1维度是相邻N阶之内的权重距离                 
                        
        #                 weight_sum = 1  #np.spacing(1)  
        #                 if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
        #                     uncertainty_dict_2[key][0, i] = 0   #如果有假正例或者漏检的，标准距离设置为0
        #                     weight_vcds = 0
        #                 else:
        #                     j = matched_list[i, 0] 
        #                     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准 
        #                     weight_vcds = gold_features[key][j].clone()
                            
        #                 for ni in range(1, N+1):   
        #                     if i-ni >=0:
        #                         weight = mask_one[i-ni]/ni
        #                         weight_sum += weight
        #                         tmp_vcds = torch.norm(torch.tensor(matched_targets[i].centroid)-torch.tensor(matched_targets[i-ni].centroid))/ni
        #                         weight_vcds += weight*tmp_vcds                                    

        #                     if i+ni<row:
        #                         weight = mask_one[i+ni]/ni
        #                         weight_sum += weight
        #                         tmp_vcds = torch.norm(torch.tensor(matched_targets[i].centroid)-torch.tensor(matched_targets[i+ni].centroid))/ni
        #                         weight_vcds += weight*tmp_vcds                                    
        #                     uncertainty_dict_2[key][ni, i] = weight_vcds/weight_sum                
        #                 # else:
        #                 #     j = matched_list[i, 0] 
        #                 #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准                    
        #                 #     weight_vcds = gold_features[key][j]
        #                 #     weight_sum = 1  #np.spacing(1)            
        #                 #     for ni in range(1, N+1):   
        #                 #         if j-ni >=0:
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight           
        #                 #             tmp_vcds = gold_features[key][j-ni]
        #                 #             weight_vcds += weight*tmp_vcds                                    

        #                 #         if j+ni<len(golds):
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight
        #                 #             tmp_vcds = gold_features[key][j+ni]
        #                 #             weight_vcds += weight*tmp_vcds                                    
        #                 #         uncertainty_dict_2[key][ni, i] = weight_vcds/weight_sum                            

        #             key = "angles_2"
        #             if key in feature_names:
        #                 if key not in uncertainty_dict_2.keys():
        #                     uncertainty_dict_2[key] = torch.zeros((N+1, row))  

        #                 weight_sum = 1  #np.spacing(1) 
        #                 angle0 = self.calculate_angle(torch.mean(matched_targets[i].keypoints[[0,2], :], dim=0), torch.mean(matched_targets[i].keypoints[[3,5], :], dim=0))    #计算椎体本身倾斜角 
        #                 if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
        #                     uncertainty_dict_2[key][0, i] = 0   #如果有假正例或者漏检的，标准角度设置为0
        #                     weight_angles = angle0
        #                 else:
        #                     j = matched_list[i, 0]                     
        #                     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准
        #                     weight_angles = gold_features[key][j]              
                            
        #                 for ni in range(1, N+1):   
        #                     if i-ni>=0 or i+ni<row:                                                
        #                         angle1 = self.calculate_angle(matched_targets[i].centroid, matched_targets[i-ni].centroid) if i-ni>=0 else self.calculate_angle(matched_targets[i+ni].centroid, matched_targets[i].centroid)                      
        #                         angle2 = self.calculate_angle(matched_targets[i+ni].centroid, matched_targets[i].centroid) if i+ni<row else self.calculate_angle(matched_targets[i].centroid, matched_targets[i-ni].centroid)
        #                         if abs(angle0-angle1)<=abs(angle0-angle2):
        #                             weight = mask_one[i-ni]/ni if i-ni>=0 else mask_one[i+ni]/ni
        #                             tmp_angles = angle0+abs(angle0-angle1)
        #                         else:
        #                             weight = mask_one[i+ni]/ni if i+ni<row else mask_one[i-ni]/ni          
        #                             tmp_angles = angle0+abs(angle0-angle2)
        #                         weight_sum += weight         
        #                         weight_angles += weight*tmp_angles
        #                     uncertainty_dict_2[key][ni, i] = weight_angles/weight_sum                
        #                 # else:
        #                 #     j = matched_list[i, 0]                     
        #                 #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准
                
        #                 #     weight_angles = gold_features[key][j]
        #                 #     weight_sum = 1  #np.spacing(1)            
        #                 #     for ni in range(1, N+1):   
        #                 #         if j-ni >=0:
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight           
        #                 #             tmp_angles = gold_features[key][j-ni]
        #                 #             weight_angles += weight*tmp_angles                                    

        #                 #         if j+ni<len(golds):
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight
        #                 #             tmp_angles = gold_features[key][j+ni]
        #                 #             weight_angles += weight*tmp_angles                                    
        #                 #         uncertainty_dict_2[key][ni, i] = weight_angles/weight_sum

        #             key = "classes_2"
        #             if key in feature_names:                
        #                 if key not in uncertainty_dict_2.keys():
        #                     uncertainty_dict_2[key] = torch.zeros((N+1, row, self.nc))
                        
        #                 weight_sum = 1  #np.spacing(1)
        #                 weight_score = matched_targets[i].feature
        #                 if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
        #                     tmp_class = torch.zeros(self.nc)
        #                     tmp_class[0] = 1
        #                     uncertainty_dict_2[key][0, i] = tmp_class   #如果有假正例或者漏检的，标准类别设置为BG
        #                 else:
        #                     j = matched_list[i, 0]                     
        #                     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准类别使用金标准

        #                 for ni in range(1, N+1):                        
        #                     if i-ni>=0:
        #                         weight = (mask_one[i-ni])/(ni)
        #                         weight_sum += weight
        #                         tmp_softmax = matched_targets[i-ni].feature
        #                         if matched_targets[i-ni].label==26:
        #                             roll_softmax =  torch.roll(tmp_softmax, -1*ni-1)
        #                         else:
        #                             roll_softmax =  torch.roll(tmp_softmax, -1*ni)
        #                         weight_score += weight*roll_softmax
        #                     if i+ni < row:
        #                         weight = (mask_one[i+ni])/(ni)
        #                         weight_sum += weight
        #                         tmp_softmax = matched_targets[i+ni].feature
        #                         if matched_targets[i].label==26:
        #                             roll_softmax =  torch.roll(tmp_softmax, ni+1)
        #                         else:
        #                             roll_softmax =  torch.roll(tmp_softmax, ni)
        #                         weight_score += weight*roll_softmax
        #                     uncertainty_dict_2[key][ni, i, :] = weight_score/weight_sum
        #                 # else:
        #                 #     j = matched_list[i, 0]                     
        #                 #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准类别使用金标准
                            
        #                 #     for ni in range(1, N+1):                        
        #                 #         if j-ni>=0:
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight
        #                 #             tmp_softmax = golds[j-ni].feature
        #                 #             roll_softmax =  np.roll(tmp_softmax, golds[j].label-golds[j-ni].label)
        #                 #             weight_score += weight*roll_softmax
        #                 #         if j+ni < len(golds):
        #                 #             weight = 1/ni
        #                 #             weight_sum += weight
        #                 #             tmp_softmax = golds[j+ni].feature
        #                 #             roll_softmax =  np.roll(tmp_softmax, golds[j].label-golds[j+ni].label)
        #                 #             weight_score += weight*roll_softmax
        #                 #         uncertainty_dict_2[key][ni, i, :] = weight_score/weight_sum
                
        #         #根据聚合的各特征值求不确定性分数进行梯度反馈(方差和KL散度)
        #         anomaly_scores, anomaly_features = self.anomaly_scores(data=uncertainty_dict_2, reduction="sum")   #"sum", "mean", "max"
        #         mask = matched_list[:,0]>-1
        #         # sum_anomaly_score = mask*anomaly_scores*anomaly_features
        #         anomaly_score = (mask*anomaly_scores*anomaly_features).sum()/len(golds)
        #         # anomaly_score = (mask*anomaly_scores).sum()/len(golds)
        # return anomaly_score


    @staticmethod
    def kpts_decode(anchor_points, pred_kpts):
        """Decodes predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def calculate_keypoints_loss(
        self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
    ):
        """
        Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            (tuple): Returns a tuple containing:
                - kpts_loss (torch.Tensor): The keypoints loss.
                - kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # TODO: any idea how to vectorize this?
        # Fill batched_keypoints with keypoints based on batch_idx
        for i in range(batch_size):
            keypoints_i = keypoints[batch_idx == i]
            batched_keypoints[i, : keypoints_i.shape[0]] = keypoints_i

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)   #【4,4800,1,1】

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        # Divide coordinates by stride
        selected_keypoints /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            gt_kpt = selected_keypoints[masks]   #【310,6,3】
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss

    def calculate_uncertainty_loss(self, golds, targets, feature_names=["distances", "angles", "classes"], cost_threshold=0.7):
        #算法思路。解决内存太小，批次不大，没法整体进行不确定性的问题，改成按照切片进行不确定性反馈训练。
        #1、计算不确定性的时候，用金标准的特征结果作为聚合0维度结果，然后聚合N阶邻居；
        #2、如果能匹配上金标准，降低不确定性分数，如果不能匹配金标准（假正例、假负例的情况，加大不确定性分数）
        feature_names = ["vcds_2", "angles_2", "classes_2"]       
        #将金标准和检测结果匹配起来
        matched_list = []   #匹配关系记录
        matched_targets = [] #汇总匹配结果
        gold_bboxes = []    
        gold_features = {}  #记录金标准特征数据
        for key in feature_names:
            gold_features[key] = []
           
        for i, vb in enumerate(golds):
            gold_bboxes.append(vb.bbox.reshape(-1, 4))            
            matched_list.append([i, -1])
            matched_targets.append(vb)
            #计算金标准特征
            key = "vcds_2"
            if key in feature_names:                
                vcds_down = np.linalg.norm(np.array(golds[i].centroid)-np.array(golds[i-1].centroid)) if i>0 else np.linalg.norm(np.array(golds[i].centroid)-np.array(golds[i+1].centroid))
                vcds_up = np.linalg.norm(np.array(golds[i].centroid)-np.array(golds[i+1].centroid)) if i<len(golds)-1 else np.linalg.norm(np.array(golds[i].centroid)-np.array(golds[i-1].centroid))
                vcds_down2up = np.linalg.norm(np.array(golds[i-1].centroid)-np.array(golds[i+1].centroid)) if i>0 and i<len(golds)-1 else (vcds_down+vcds_up)
                gold_features[key].append((vcds_down+vcds_up+vcds_down2up)/4) 
            key = "angles_2"
            if key in feature_names:                
                angle0 = self.calculate_angle(np.mean(golds[i].keypoints[[0,2], :], axis=0), np.mean(golds[i].keypoints[[3,5], :], axis=0))    #计算椎体本身倾斜角
                angle1 = self.calculate_angle(golds[i].centroid, golds[i-1].centroid) if i>0 else self.calculate_angle(golds[i+1].centroid, golds[i].centroid)                      
                angle2 = self.calculate_angle(golds[i+1].centroid, golds[i].centroid) if i<len(golds)-1 else self.calculate_angle(golds[i].centroid, golds[i-1].centroid)
                gold_features[key].append(angle0+min(abs(angle0-angle1), abs(angle0-angle2)))
            key = "classes_2"
            if key in feature_names:                
                gold_features[key].append(golds[i].feature)

        gold_bboxes = np.concatenate(gold_bboxes, 0)
        
        pred_bboxes = []
        for vb in targets:
            pred_bboxes.append(vb.bbox.reshape(-1, 4))
        pred_bboxes = np.concatenate(pred_bboxes, 0)
        #通过匈牙利算法来匹配金标准和检测结果
        cost_matrix = 1. - IOU(gold_bboxes, pred_bboxes, "iou", "xyxy")              #[num_golds, num_preds] 
        cost_matrix[cost_matrix > cost_threshold] = cost_threshold + 1e-5
        bboxes1_indices, bboxes2_indices = linear_assignment(cost_matrix)            #用匈牙利算法计算出匹配的target
        
        for p_i, vb in enumerate(targets):                     
            if p_i not in bboxes2_indices:                           #如果有pred_target没有匹配上，则加进来
                matched_list.append([-1, p_i])
                matched_targets.append(vb)
        for row, col in zip(bboxes1_indices, bboxes2_indices):
            if cost_matrix[row, col] < cost_threshold:               #判断是否有效的配对
                matched_list[row][1] = col                           #如果匹配上了，则更新为pred_target
                matched_targets[row] = targets[col]
            else:
                matched_list.append([-1, col])                      #否则把pred_target给加入进来
                matched_targets.append(targets[col])        

        sorted_id = sorted(range(len(matched_targets)), key=lambda i: matched_targets[i].centroid[1], reverse=True)                          
        matched_targets.sort(key=lambda vb: vb.centroid[1], reverse=True)             #按照y坐标排序，从下到上            
        matched_list = np.array(matched_list)
        matched_list = matched_list[sorted_id] 
       
        # mask = matched_list>=0   #用mask    
        mask = matched_list>=-1    #不用mask         
        mask_one = mask.sum(-1)/2

        #预定义
        N = 3   #设定邻居数，表示聚合时用到的邻居数,自身设为0阶，N=3指上面3个，下面3个，前面3个，后面3个
        uncertainty_dict_2 = {}  #不确定性特征字典
        row = len(matched_targets)
        for i, mt in enumerate(matched_targets):     #每个匹配后的结果进行特征聚合            
            key = "vcds_2"                 #distance of vertebral centroid  
            if key in feature_names:                    
                if key not in uncertainty_dict_2.keys():
                    uncertainty_dict_2[key] = np.zeros((N+1, row))        #0维度实际距离, 1维度是相邻N阶之内的权重距离                 
                 
                weight_sum = 1  #np.spacing(1)  
                if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
                    uncertainty_dict_2[key][0, i] = 0   #如果有假正例或者漏检的，标准距离设置为0
                    weight_vcds = 0
                else:
                    j = matched_list[i, 0] 
                    uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准 
                    weight_vcds = gold_features[key][j].copy()
                    
                for ni in range(1, N+1):   
                    if i-ni >=0:
                        weight = mask_one[i-ni]/ni
                        weight_sum += weight
                        tmp_vcds = np.linalg.norm(np.array(matched_targets[i].centroid)-np.array(matched_targets[i-ni].centroid))/ni
                        weight_vcds += weight*tmp_vcds                                    

                    if i+ni<row:
                        weight = mask_one[i+ni]/ni
                        weight_sum += weight
                        tmp_vcds = np.linalg.norm(np.array(matched_targets[i].centroid)-np.array(matched_targets[i+ni].centroid))/ni
                        weight_vcds += weight*tmp_vcds                                    
                    uncertainty_dict_2[key][ni, i] = weight_vcds/weight_sum                
                # else:
                #     j = matched_list[i, 0] 
                #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准                    
                #     weight_vcds = gold_features[key][j]
                #     weight_sum = 1  #np.spacing(1)            
                #     for ni in range(1, N+1):   
                #         if j-ni >=0:
                #             weight = 1/ni
                #             weight_sum += weight           
                #             tmp_vcds = gold_features[key][j-ni]
                #             weight_vcds += weight*tmp_vcds                                    

                #         if j+ni<len(golds):
                #             weight = 1/ni
                #             weight_sum += weight
                #             tmp_vcds = gold_features[key][j+ni]
                #             weight_vcds += weight*tmp_vcds                                    
                #         uncertainty_dict_2[key][ni, i] = weight_vcds/weight_sum                            

            key = "angles_2"
            if key in feature_names:
                if key not in uncertainty_dict_2.keys():
                    uncertainty_dict_2[key] = np.zeros((N+1, row))  

                weight_sum = 1  #np.spacing(1) 
                angle0 = self.calculate_angle(np.mean(matched_targets[i].keypoints[[0,2], :], axis=0), np.mean(matched_targets[i].keypoints[[3,5], :], axis=0))    #计算椎体本身倾斜角 
                if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
                    uncertainty_dict_2[key][0, i] = 0   #如果有假正例或者漏检的，标准角度设置为0
                    weight_angles = angle0
                else:
                    j = matched_list[i, 0]                     
                    uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准
                    weight_angles = gold_features[key][j]              
                    
                for ni in range(1, N+1):   
                    if i-ni>=0 or i+ni<row:                                                
                        angle1 = self.calculate_angle(matched_targets[i].centroid, matched_targets[i-ni].centroid) if i-ni>=0 else self.calculate_angle(matched_targets[i+ni].centroid, matched_targets[i].centroid)                      
                        angle2 = self.calculate_angle(matched_targets[i+ni].centroid, matched_targets[i].centroid) if i+ni<row else self.calculate_angle(matched_targets[i].centroid, matched_targets[i-ni].centroid)
                        if abs(angle0-angle1)<=abs(angle0-angle2):
                            weight = mask_one[i-ni]/ni if i-ni>=0 else mask_one[i+ni]/ni
                            tmp_angles = angle0+abs(angle0-angle1)
                        else:
                            weight = mask_one[i+ni]/ni if i+ni<row else mask_one[i-ni]/ni          
                            tmp_angles = angle0+abs(angle0-angle2)
                        weight_sum += weight         
                        weight_angles += weight*tmp_angles
                    uncertainty_dict_2[key][ni, i] = weight_angles/weight_sum                
                # else:
                #     j = matched_list[i, 0]                     
                #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准距离使用金标准
           
                #     weight_angles = gold_features[key][j]
                #     weight_sum = 1  #np.spacing(1)            
                #     for ni in range(1, N+1):   
                #         if j-ni >=0:
                #             weight = 1/ni
                #             weight_sum += weight           
                #             tmp_angles = gold_features[key][j-ni]
                #             weight_angles += weight*tmp_angles                                    

                #         if j+ni<len(golds):
                #             weight = 1/ni
                #             weight_sum += weight
                #             tmp_angles = gold_features[key][j+ni]
                #             weight_angles += weight*tmp_angles                                    
                #         uncertainty_dict_2[key][ni, i] = weight_angles/weight_sum

            key = "classes_2"
            if key in feature_names:                
                if key not in uncertainty_dict_2.keys():
                    uncertainty_dict_2[key] = np.zeros((N+1, row, self.nc))
                
                weight_sum = 1  #np.spacing(1)
                weight_score = matched_targets[i].feature
                if matched_list[i,0]==-1 or matched_list[i, 1]==-1:
                    tmp_class = np.zeros(self.nc)
                    tmp_class[0] = 1
                    uncertainty_dict_2[key][0, i] = tmp_class   #如果有假正例或者漏检的，标准类别设置为BG
                else:
                    j = matched_list[i, 0]                     
                    uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准类别使用金标准

                for ni in range(1, N+1):                        
                    if i-ni>=0:
                        weight = (mask_one[i-ni])/(ni)
                        weight_sum += weight
                        tmp_softmax = matched_targets[i-ni].feature
                        if matched_targets[i-ni].label==26:
                            roll_softmax =  np.roll(tmp_softmax, -1*ni-1)
                        else:
                            roll_softmax =  np.roll(tmp_softmax, -1*ni)
                        weight_score += weight*roll_softmax
                    if i+ni < row:
                        weight = (mask_one[i+ni])/(ni)
                        weight_sum += weight
                        tmp_softmax = matched_targets[i+ni].feature
                        if matched_targets[i].label==26:
                            roll_softmax =  np.roll(tmp_softmax, ni+1)
                        else:
                            roll_softmax =  np.roll(tmp_softmax, ni)
                        weight_score += weight*roll_softmax
                    uncertainty_dict_2[key][ni, i, :] = weight_score/weight_sum
                # else:
                #     j = matched_list[i, 0]                     
                #     uncertainty_dict_2[key][0, i] = gold_features[key][j]   #如果是真正例，标准类别使用金标准
                    
                #     for ni in range(1, N+1):                        
                #         if j-ni>=0:
                #             weight = 1/ni
                #             weight_sum += weight
                #             tmp_softmax = golds[j-ni].feature
                #             roll_softmax =  np.roll(tmp_softmax, golds[j].label-golds[j-ni].label)
                #             weight_score += weight*roll_softmax
                #         if j+ni < len(golds):
                #             weight = 1/ni
                #             weight_sum += weight
                #             tmp_softmax = golds[j+ni].feature
                #             roll_softmax =  np.roll(tmp_softmax, golds[j].label-golds[j+ni].label)
                #             weight_score += weight*roll_softmax
                #         uncertainty_dict_2[key][ni, i, :] = weight_score/weight_sum
        
        #根据聚合的各特征值求不确定性分数进行梯度反馈(方差和KL散度)
        anomaly_scores, anomaly_features = self.anomaly_scores(data=uncertainty_dict_2, reduction="sum")   #"sum", "mean", "max"
        mask = matched_list[:,0]>-1
        # sum_anomaly_score = mask*anomaly_scores*anomaly_features
        anomaly_score = (mask*anomaly_scores*anomaly_features).sum()/len(golds)
        # anomaly_score = (mask*anomaly_scores).sum()/len(golds)
        return anomaly_score 

    def calculate_angle(self, point1, point2):
        x1, y1 = point1
        x2, y2 = point2
        angle = 0
        if x1==x2:
            angle = 90
        elif y1==y2:
            angle = 0 if x1>x2 else 180
        else:
            slope = (y1-y2)/(x1-x2)
            angle = (0 if slope>0 else 180) + np.rad2deg(np.arctan(slope))       #向上方向直线与X轴负方向的夹角，图像坐标系，原点在左上角，slope正负值是相反的，与point1，point2的顺序无关
            if angle>270:
                print(f"角度超过了270度：{angle}")
        return angle


    def anomaly_scores(self, data, reduction="mean"):
        #data is dict {vcds_2: [T, num_detects], }
        #reduction in ["sum", "mean", "max", "median"]
        anomaly_scores = []
        anomaly_features =[]
        for key, value in data.items():
            if "class" in key:
                cls_kl_feature = np.zeros(value.shape[:2]) 
                for ti, t_value in enumerate(value):                    
                    for pi, p in enumerate(t_value):
                        q = value[0, pi]+np.spacing(1)
                        cls_kl_feature[ti, pi] = entropy(p, q)
                anomaly_scores.append(cls_kl_feature.mean(axis=0))    #[r]
                anomaly_features.append((cls_kl_feature[0]-cls_kl_feature[-1])**2)
            else:
                anomaly_scores.append(np.var(value, axis=0)/np.mean(value))
                anomaly_features.append((value[0]-value[-1])**2/np.mean(value))

        anomaly_scores = np.array(anomaly_scores).mean(0)
        anomaly_features = np.array(anomaly_features).mean(0)    
        
            # if reduction == "sum":
            #     anomaly_score += np.sum(score)
            # elif reduction == "mean":
            #     anomaly_score += np.mean(score)
            # elif reduction == "median":
            #     anomaly_score += np.median(score)
            # elif reduction == "max":
            #     anomaly_score += np.max(score)
                
        return anomaly_scores, anomaly_features


class v8ClassificationLoss:
    """Criterion class for computing training losses."""

    def __call__(self, preds, batch):
        """Compute the classification loss between predictions and true labels."""
        loss = torch.nn.functional.cross_entropy(preds, batch["cls"], reduction="mean")
        loss_items = loss.detach()
        return loss, loss_items


class v8OBBLoss(v8DetectionLoss):
    def __init__(self, model):
        """
        Initializes v8OBBLoss with model, assigner, and rotated bbox loss.

        Note model must be de-paralleled.
        """
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(self.reg_max - 1, use_dfl=self.use_dfl).to(self.device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-obb.pt data=dota8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(self, anchor_points, pred_dist, pred_angle):
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)
