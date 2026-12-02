import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'third_party', 'NeRF_RPN', 'nerf_rpn'))

from eval import evaluate_box_proposals_ap, evaluate_box_proposals_recall
from model.anchor import AnchorGenerator3D, RPNHead
from model.feature_extractor import SwinTransformer_FPN
from model.nerf_rpn import NeRFRegionProposalNetwork

ANCHOR_SIZES = ((8,), (16,), (32,), (64,))
ASPECT_RATIOS = (((1., 1., 1.), (1., 1., 2.), (1., 2., 2.), (1., 1., 3.), (1., 3., 3.)),) * len(ANCHOR_SIZES)


class NeRFRPN(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        backbone = SwinTransformer_FPN(patch_size=[4, 4, 4], embed_dim=96, depths=[2, 2, 18, 2],
                                       num_heads=[3, 6, 12, 24], window_size=[4, 4, 4],
                                       stochastic_depth_prob=0.1, expand_dim=True)
        anchor_generator = AnchorGenerator3D(ANCHOR_SIZES, ASPECT_RATIOS, is_normalized=False)
        head = RPNHead(backbone.out_channels, anchor_generator.num_anchors_per_location()[0], 4, rotate=True)
        state = torch.load(checkpoint, map_location='cpu')
        backbone.load_state_dict(state['backbone_state_dict'])
        head.load_state_dict(state['rpn_head_state_dict'])
        self.model = NeRFRegionProposalNetwork(
            backbone, anchor_generator, head,
            rpn_pre_nms_top_n_train=2500, rpn_pre_nms_top_n_test=2500,
            rpn_post_nms_top_n_train=2500, rpn_post_nms_top_n_test=2500,
            rpn_nms_thresh=0.3, rpn_fg_iou_thresh=0.2, rpn_bg_iou_thresh=0.1,
            rpn_batch_size_per_mesh=256, rpn_positive_fraction=0.5, rpn_score_thresh=0.0,
            rotated_bbox=True, reg_loss_type='smooth_l1')
        self.model.eval().requires_grad_(False)

    def loss(self, grid, boxes):
        self.model.rpn.training = True
        try:
            _, losses, _ = self.model([grid], [boxes])
        finally:
            self.model.rpn.training = False
        return losses['loss_objectness'] + 5.0 * losses['loss_rpn_box_reg']

    @torch.no_grad()
    def evaluate(self, grid, boxes, limits=(300, 1000, 2500)):
        (_, proposals, _), _, scores = self.model([grid], [boxes])
        proposals, scores, gt = [proposals[0][:, :7].cpu()], [scores[0].cpu()], [boxes.cpu()]
        out = {}
        for k in limits:
            for t in (25, 50):
                r = evaluate_box_proposals_recall(proposals, scores, gt, thresholds=torch.tensor([t / 100.]), limit=k)
                out[f'recall{t}@{k}'] = r['ar'].item() * 100
        for t in (25, 50):
            out[f'ap{t}'] = evaluate_box_proposals_ap(proposals, scores, gt, iou_thresh=t / 100., top_k=None)['ap'].item() * 100
        return out
