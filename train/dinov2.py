import copy

import torch
from mmseg.models.segmentors import EncoderDecoder
from mmseg.registry import MODELS
from mmseg.utils import add_prefix

from fresh.hook_dinov2 import fresh_backbones, fresh_styling

from .losses import retrospection_loss, style_consistency_m2f
from .reference import attach_reference

REFERENCE_DROP = ('fresh', 'style_slot_index', 'reins_config', 'lora_cfg')


def feature_batch(x):
    if isinstance(x, torch.Tensor):
        return x.shape[0] if x.dim() == 4 else None
    if isinstance(x, (list, tuple)):
        for item in x:
            n = feature_batch(item)
            if n is not None:
                return n
    return None


def feature_levels(x):
    return x if isinstance(x[0], torch.Tensor) else x[0]


class FreSHMask2FormerSegmentorMixin:

    def __init__(self, *args, style_consistency_weight=10.0, retrospection=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.style_consistency_weight = float(style_consistency_weight)
        self.retrospection = None
        if retrospection is not None and retrospection.get('enabled', True):
            self.retrospection = dict(retrospection)
            ref_cfg = copy.deepcopy(kwargs['backbone'])
            for key in REFERENCE_DROP:
                ref_cfg.pop(key, None)
            ref_cfg['type'] = 'DinoVisionTransformer'
            attach_reference(self, ref_cfg)

    def train(self, mode=True):
        super().train(mode)
        if self.retrospection is not None:
            self.imnet_backbone.eval()
        return self

    def fresh_operator(self):
        found = fresh_backbones(self.backbone)
        return found[0].fresh if found else None

    def fresh_tap(self, inputs):
        return fresh_backbones(self.backbone)[0].forward_tap(inputs)

    def retrospection_term(self, inputs, x, samples):
        r = self.retrospection
        with torch.no_grad():
            ref = [f.detach() for f in feature_levels(self.imnet_backbone(inputs))]
        feats = feature_levels(x)
        gt = torch.stack([s.gt_sem_seg.data for s in samples], dim=0)
        repeat = len(samples) // inputs.shape[0]
        head = self.decode_head
        total = 0.
        for layer, w in zip(r['layers'], r['layer_weights']):
            total = total + w * retrospection_loss(
                feats[layer], ref[layer].repeat(repeat, 1, 1, 1), gt, kind=r['distance'],
                classes=r.get('classes'), scale_min_ratio=r.get('scale_min_ratio', 0.75),
                num_classes=head.num_classes, ignore_index=head.ignore_index)
        return r['weight'] * total

    def loss(self, inputs, data_samples):
        styled = bool(fresh_backbones(self.backbone))
        if not styled and self.retrospection is None:
            return super().loss(inputs, data_samples)
        with fresh_styling(self.backbone):
            x = self.extract_feat(inputs)
        n = len(data_samples)
        samples = list(data_samples)
        if styled:
            got = feature_batch(x)
            if got != 2 * n:
                raise RuntimeError(f'FreSH slot on, but the backbone returned {got} rows for {n} images')
            samples = samples + samples
        head = self.decode_head
        gt_instances, img_metas = head._seg_data_to_instance_data(samples)
        all_cls_scores, all_mask_preds = head(x, samples)
        head_losses = head.loss_by_feat(all_cls_scores, all_mask_preds, gt_instances, img_metas)
        if styled and self.style_consistency_weight > 0:
            head_losses['loss_style_con'] = style_consistency_m2f(
                all_cls_scores, all_mask_preds, self.style_consistency_weight)
        losses = add_prefix(head_losses, 'decode')
        if self.with_auxiliary_head:
            losses.update(self._auxiliary_head_forward_train(x, samples))
        if self.retrospection is not None:
            losses['src.loss_imnet_feat_dist'] = self.retrospection_term(inputs, x, samples)
        return losses


@MODELS.register_module()
class FreSHDinoEncoderDecoder(FreSHMask2FormerSegmentorMixin, EncoderDecoder):
    pass
