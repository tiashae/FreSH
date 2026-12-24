import torch
import torch.nn.functional as F


def kl_div_legacy(logq, p):
    p_safe = torch.where(p > 0, p, torch.ones_like(p))
    out = torch.where(p > 0, p * (p_safe.log() - logq), torch.zeros_like(p))
    return out.sum() / p.shape[0]


def js_consistency(probs, weight, clamp_min=1e-7):
    im_prob, aug_prob = probs.chunk(2, dim=0)
    num_classes = im_prob.size(1)
    aug_prob = aug_prob.permute(0, 2, 3, 1).reshape(-1, num_classes)
    im_prob = im_prob.permute(0, 2, 3, 1).reshape(-1, num_classes)
    p_mixture = torch.clamp((aug_prob + im_prob) / 2., clamp_min, 1).log()
    return weight * (kl_div_legacy(p_mixture, aug_prob) + kl_div_legacy(p_mixture, im_prob)) / 2.


def style_consistency(seg_logits, weight):
    return js_consistency(F.softmax(seg_logits, dim=1), weight)


def mask2former_class_probs(cls_logits, mask_logits, denom_min=1e-12):
    with torch.autocast(device_type=cls_logits.device.type, enabled=False):
        cls_score = F.softmax(cls_logits.float(), dim=-1)[..., :-1]
        mask_pred = mask_logits.float().sigmoid()
        seg = torch.einsum('bqc,bqhw->bchw', cls_score, mask_pred)
        return seg / seg.sum(dim=1, keepdim=True).clamp_min(denom_min)


def style_consistency_m2f(all_cls_scores, all_mask_preds, weight):
    probs = mask2former_class_probs(all_cls_scores[-1], all_mask_preds[-1])
    return js_consistency(probs, weight)


def downscale_label_ratio(gt, scale_factor, min_ratio, num_classes, ignore_index=255):
    out = gt.clone()
    out[out == ignore_index] = num_classes
    out = F.one_hot(out.squeeze(1), num_classes=num_classes + 1).permute(0, 3, 1, 2)
    out = F.avg_pool2d(out.float(), kernel_size=scale_factor)
    ratio, out = torch.max(out, dim=1, keepdim=True)
    out[out == num_classes] = ignore_index
    out[ratio < min_ratio] = ignore_index
    return out


def pixel_feature_distance(f1, f2, kind):
    if kind == 'l2':
        return torch.norm(f1 - f2, dim=1, p=2)
    if kind == 'mse':
        return F.mse_loss(f1, f2, reduction='none').mean(1)
    raise ValueError(f'unknown feature distance {kind!r}')


def retrospection_loss(feat, feat_imnet, gt, kind='l2', classes=None, scale_min_ratio=0.75,
                       num_classes=19, ignore_index=255):
    dist = pixel_feature_distance(feat, feat_imnet, kind)
    if classes is None:
        return dist.mean()
    scale = gt.shape[-1] // feat.shape[-1]
    gt_small = downscale_label_ratio(gt, scale, scale_min_ratio, num_classes, ignore_index).long().detach()
    fd_classes = torch.tensor(classes, device=gt.device)
    mask = torch.any(gt_small[..., None] == fd_classes, -1)
    dist = dist[mask.squeeze(1)]
    if dist.numel() == 0:
        return dist.sum()
    return dist.mean()
