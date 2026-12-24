import json
import os.path as osp

import numpy as np
import torch
from mmengine.dataset import BaseDataset
from mmseg.registry import DATASETS


def rcs_class_probs(data_root, temperature):
    with open(osp.join(data_root, 'sample_class_stats.json'), 'r') as f:
        sample_class_stats = json.load(f)
    overall = {}
    for s in sample_class_stats:
        s.pop('file')
        for c, n in s.items():
            c = int(c)
            overall[c] = overall.get(c, 0) + n
    overall = dict(sorted(overall.items(), key=lambda item: item[1]))
    freq = torch.tensor(list(overall.values()))
    freq = freq / torch.sum(freq)
    freq = 1 - freq
    freq = torch.softmax(freq / temperature, dim=-1)
    return list(overall.keys()), freq.numpy()


@DATASETS.register_module()
class RareClassSamplingDataset:

    def __init__(self, dataset, stats_root, min_pixels=3000, class_temp=0.01, min_crop_ratio=0.5, enabled=True):
        self.dataset = DATASETS.build(dataset) if isinstance(dataset, dict) else dataset
        self.metainfo = self.dataset.metainfo
        self.enabled = enabled
        if not enabled:
            return
        self.min_pixels = min_pixels
        self.min_crop_ratio = min_crop_ratio
        self.classes, self.class_probs = rcs_class_probs(stats_root, class_temp)
        with open(osp.join(stats_root, 'samples_with_class.json'), 'r') as f:
            samples_with_class = json.load(f)
        samples_with_class = {int(k): v for k, v in samples_with_class.items() if int(k) in self.classes}
        self.samples_with_class = {}
        for c in self.classes:
            files = [f.split('/')[-1] for f, pixels in samples_with_class[c] if pixels > self.min_pixels]
            if not files:
                raise ValueError(f'no sample has more than {self.min_pixels} pixels of class {c}')
            self.samples_with_class[c] = files
        self.file_to_idx = {}
        for i in range(len(self.dataset)):
            self.file_to_idx[osp.basename(self.dataset.get_data_info(i)['seg_map_path'])] = i

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if not self.enabled:
            return self.dataset[idx]
        sample = None
        while sample is None:
            c = np.random.choice(self.classes, p=self.class_probs)
            f = np.random.choice(self.samples_with_class[c])
            i = self.file_to_idx[f]
            sample = self.dataset.prepare_data(i)
        if self.min_crop_ratio > 0:
            for _ in range(10):
                n_class = torch.sum(sample['data_samples'].gt_sem_seg.data == c)
                if n_class > self.min_pixels * self.min_crop_ratio:
                    break
                sample = self.dataset.prepare_data(i)
        return sample
