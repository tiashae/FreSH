import random

import numpy as np
from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS
from PIL import Image
from scipy import ndimage
from torchvision import transforms as tvt


def pil_resize(arr, size, resample):
    return np.array(Image.fromarray(arr).resize(size, resample))


@TRANSFORMS.register_module()
class RandomSizeAndCrop(BaseTransform):

    def __init__(self, crop_size=768, scale_min=0.5, scale_max=2.0, pre_size=None, crop_nopad=False, pad_val=0,
                 seg_pad_val=255):
        self.crop_size = (crop_size, crop_size) if isinstance(crop_size, int) else tuple(crop_size)
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.pre_size = pre_size
        self.crop_nopad = crop_nopad
        self.pad_val = pad_val
        self.seg_pad_val = seg_pad_val

    def transform(self, results):
        img = results['img']
        seg_fields = list(results.get('seg_fields', []))
        h, w = img.shape[:2]
        for key in seg_fields:
            if results[key].shape[:2] != (h, w):
                return None
        if self.pre_size is None:
            scale = 1.
        elif h < w:
            scale = self.pre_size / h
        else:
            scale = self.pre_size / w
        scale *= random.uniform(self.scale_min, self.scale_max)
        w, h = int(w * scale), int(h * scale)
        centroid = results.get('centroid')
        if centroid is not None:
            centroid = [int(c * scale) for c in centroid]
        img = pil_resize(img, (w, h), Image.Resampling.BICUBIC)
        segs = {k: pil_resize(results[k], (w, h), Image.Resampling.NEAREST) for k in seg_fields}
        th, tw = self.crop_size
        if not (w == tw and h == th):
            if self.crop_nopad:
                if th > h or tw > w:
                    th = tw = min(w, h)
            else:
                pad_h = (th - h) // 2 + 1 if th > h else 0
                pad_w = (tw - w) // 2 + 1 if tw > w else 0
                if pad_h or pad_w:
                    img = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), constant_values=self.pad_val)
                    segs = {k: np.pad(v, ((pad_h, pad_h), (pad_w, pad_w)), constant_values=self.seg_pad_val)
                            for k, v in segs.items()}
                    h, w = img.shape[:2]
            if centroid is not None:
                c_x, c_y = centroid
                x1 = min(w - tw, max(0, random.randint(c_x - tw, c_x)))
                y1 = min(h - th, max(0, random.randint(c_y - th, c_y)))
            else:
                x1 = 0 if w == tw else random.randint(0, w - tw)
                y1 = 0 if h == th else random.randint(0, h - th)
            img = img[y1:y1 + th, x1:x1 + tw]
            segs = {k: v[y1:y1 + th, x1:x1 + tw] for k, v in segs.items()}
        if (th, tw) != self.crop_size:
            size = (self.crop_size[1], self.crop_size[0])
            img = pil_resize(np.ascontiguousarray(img), size, Image.Resampling.BICUBIC)
            segs = {k: pil_resize(np.ascontiguousarray(v), size, Image.Resampling.NEAREST) for k, v in segs.items()}
        results['img'] = np.ascontiguousarray(img)
        for k, v in segs.items():
            results[k] = np.ascontiguousarray(v)
        results['img_shape'] = results['img'].shape[:2]
        return results


@TRANSFORMS.register_module()
class RandomColorJitter(BaseTransform):

    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, prob=0.5, bgr=True):
        self.jitter = tvt.RandomApply([tvt.ColorJitter(brightness, contrast, saturation, hue)], p=prob)
        self.bgr = bgr

    def transform(self, results):
        img = results['img'][..., ::-1] if self.bgr else results['img']
        img = np.array(self.jitter(Image.fromarray(np.ascontiguousarray(img))))
        results['img'] = np.ascontiguousarray(img[..., ::-1] if self.bgr else img)
        return results


@TRANSFORMS.register_module()
class RandomGaussianBlur(BaseTransform):

    def __init__(self, sigma_min=0.15, sigma_range=1.15, truncate=4.0):
        self.sigma_min = sigma_min
        self.sigma_range = sigma_range
        self.truncate = truncate

    def transform(self, results):
        sigma = self.sigma_min + random.random() * self.sigma_range
        img = np.multiply(results['img'], 1. / 255, dtype=np.float64)
        img = ndimage.gaussian_filter(img, sigma=(sigma, sigma, 0), mode='nearest', truncate=self.truncate)
        img *= 255
        results['img'] = img.astype(np.uint8)
        return results
