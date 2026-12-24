import copy

import torch
from mmseg.models.segmentors import EncoderDecoder
from mmseg.models.utils import resize
from mmseg.registry import MODELS
from mmseg.utils import add_prefix

from .losses import retrospection_loss, style_consistency
from .reference import attach_reference


def unwrap(model):
    return model.module if hasattr(model, 'module') else model


@MODELS.register_module()
class FreSHEncoderDecoder(EncoderDecoder):

    def __init__(self, backbone, style_consistency_weight=10.0, consistency_on='logits',
                 retrospection=None, **kwargs):
        super().__init__(backbone=backbone, **kwargs)
        if consistency_on not in ('logits', 'input'):
            raise ValueError(f'consistency_on must be logits or input, got {consistency_on!r}')
        self.style_consistency_weight = float(style_consistency_weight)
        self.consistency_on = consistency_on
        self.retrospection = None
        if retrospection is not None and retrospection.get('enabled', True):
            self.retrospection = dict(retrospection)
            imnet_cfg = copy.deepcopy(backbone)
            imnet_cfg.pop('fresh', None)
            attach_reference(self, imnet_cfg)

    def train(self, mode=True):
        super().train(mode)
        if self.retrospection is not None:
            self.imnet_backbone.eval()
        return self

    def fresh_operator(self):
        return getattr(self.backbone, 'fresh', None)

    def fresh_tap(self, inputs):
        return self.backbone.forward_tap(inputs)

    def loss(self, inputs, data_samples):
        x = self.extract_feat(inputs)
        n = inputs.shape[0]
        doubled = x[0].shape[0] == 2 * n
        samples = list(data_samples) + list(data_samples) if doubled else list(data_samples)
        seg_logits = self.decode_head.forward(x)
        losses = dict()
        losses.update(add_prefix(self.decode_head.loss_by_feat(seg_logits, samples), 'decode'))
        if self.with_auxiliary_head:
            losses.update(self._auxiliary_head_forward_train(x, samples))
        if self.retrospection is not None:
            r = self.retrospection
            gt = torch.stack([s.gt_sem_seg.data for s in samples], dim=0)
            with torch.no_grad():
                imnet_in = inputs.repeat(2, 1, 1, 1) if doubled else inputs
                feat_imnet = [f.detach() for f in self.imnet_backbone(imnet_in)]
            total = 0.
            for layer, w in zip(r['layers'], r['layer_weights']):
                total = total + w * retrospection_loss(
                    x[layer], feat_imnet[layer], gt, kind=r['distance'], classes=r.get('classes'),
                    scale_min_ratio=r.get('scale_min_ratio', 0.75), num_classes=self.decode_head.num_classes,
                    ignore_index=self.decode_head.ignore_index)
            losses['src.loss_imnet_feat_dist'] = r['weight'] * total
        if self.style_consistency_weight > 0 and doubled:
            logits = seg_logits
            if self.consistency_on == 'input':
                logits = resize(logits, size=inputs.shape[2:], mode='bilinear',
                                align_corners=self.align_corners)
            losses['style.loss_style_con'] = style_consistency(logits, self.style_consistency_weight)
        return losses
