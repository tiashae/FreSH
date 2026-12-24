import json
import math
import os
import os.path as osp
from multiprocessing import Pool

import mmcv
import numpy as np
import torch
from mmengine.dist import barrier, get_dist_info, sync_random_seed
from mmengine.logging import print_log
from mmseg.registry import DATA_SAMPLERS, DATASETS
from PIL import Image
from torch.utils.data import Sampler


def tile_locations(tile, height, width):
    return [(x * tile, y * tile) for y in range(height // tile) for x in range(width // tile)]


def image_record(task):
    img_path, seg_path, tile, num_classes = task
    label = mmcv.imread(seg_path, flag='unchanged', backend='pillow').squeeze().astype(np.uint8)
    height, width = label.shape[:2]
    with Image.open(img_path) as img:
        size_ok = img.size == (width, height)
    centroids = []
    locations = tile_locations(tile, height, width)
    if locations:
        ys = np.repeat(np.arange(tile, dtype=np.float64), tile)
        xs = np.tile(np.arange(tile, dtype=np.float64), tile)
    for x0, y0 in locations:
        values = label[y0:y0 + tile, x0:x0 + tile].ravel()
        count = np.bincount(values, minlength=256)
        sum_y = np.bincount(values, weights=ys, minlength=256)
        sum_x = np.bincount(values, weights=xs, minlength=256)
        for c in range(num_classes):
            if count[c]:
                centroids.append([c, int(sum_x[c] / count[c]) + x0, int(sum_y[c] / count[c]) + y0])
    return [bool(size_ok), centroids]


def compute_records(files, tile, num_classes, nproc):
    tasks = [(img, seg, tile, num_classes) for img, seg in files]
    if nproc > 1:
        with Pool(nproc) as pool:
            return pool.map(image_record, tasks, chunksize=32)
    return [image_record(t) for t in tasks]


def read_records(path, header):
    if not osp.isfile(path):
        return None
    with open(path, 'r') as f:
        data = json.load(f)
    if any(data.get(k) != v for k, v in header.items()):
        return None
    return data['records']


def write_records(path, header, records):
    if osp.dirname(path):
        os.makedirs(osp.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(dict(header, records=records), f)
    os.replace(tmp, path)


def random_sampling(length, num, rng):
    indices = np.arange(length)
    rng.shuffle(indices)
    return [int(indices[i % length]) for i in range(num)]


@DATASETS.register_module()
class ClassUniformDataset:

    def __init__(self, dataset, num_classes=19, class_uniform_pct=0.5, class_uniform_tile=1024, centroid_file=None,
                 skip_size_mismatch=True, nproc=8):
        self.dataset = DATASETS.build(dataset) if isinstance(dataset, dict) else dataset
        if hasattr(self.dataset, 'full_init'):
            self.dataset.full_init()
        self.metainfo = self.dataset.metainfo
        self.num_classes = num_classes
        self.class_uniform_pct = class_uniform_pct
        self.class_uniform_tile = class_uniform_tile
        self.centroid_file = centroid_file
        self.nproc = nproc
        files = []
        for i in range(len(self.dataset)):
            info = self.dataset.get_data_info(i)
            if info.get('reduce_zero_label') or info.get('label_map'):
                raise ValueError('ClassUniformDataset does not support reduce_zero_label or label_map')
            files.append((info['img_path'], info['seg_map_path']))
        records = self._records(files)
        self.size_mismatch = [osp.basename(files[i][0]) for i, r in enumerate(records) if not r[0]]
        self.images = [i for i, r in enumerate(records) if r[0] or not skip_size_mismatch]
        per_class = {c: [] for c in range(num_classes)}
        for i in self.images:
            for c, x, y in records[i][1]:
                per_class[c].append((i, x, y))
        self.class_offset = {}
        flat = []
        for c in range(num_classes):
            if per_class[c]:
                self.class_offset[c] = (len(flat), len(per_class[c]))
                flat.extend(per_class[c])
        self.centroids = np.asarray(flat, dtype=np.int64).reshape(-1, 3)
        print_log(f'ClassUniformDataset: {len(files)} frames, {len(self.size_mismatch)} with image/label size '
                  f'mismatch, {len(self.images)} used; tile {class_uniform_tile}, pct {class_uniform_pct}; '
                  f'centroids per class {self.num_class_centroids()}; epoch length {self.epoch_length()}',
                  logger='current')

    def _records(self, files):
        header = dict(tile=self.class_uniform_tile, num_classes=self.num_classes,
                      files=[osp.basename(seg) for _, seg in files])
        if self.centroid_file is None:
            return compute_records(files, self.class_uniform_tile, self.num_classes, self.nproc)
        rank, world_size = get_dist_info()
        if rank == 0 and read_records(self.centroid_file, header) is None:
            records = compute_records(files, self.class_uniform_tile, self.num_classes, self.nproc)
            write_records(self.centroid_file, header, records)
        if world_size > 1:
            barrier()
        records = read_records(self.centroid_file, header)
        if records is None:
            raise RuntimeError(f'{self.centroid_file} does not match the dataset')
        return records

    def num_class_centroids(self):
        return {c: n for c, (_, n) in self.class_offset.items()}

    def epoch_length(self):
        n = len(self.images)
        num_per_class = int(n * self.class_uniform_pct / self.num_classes)
        return n - num_per_class * self.num_classes + num_per_class * len(self.class_offset)

    def epoch_indices(self, rng):
        n = len(self.images)
        num_per_class = int(n * self.class_uniform_pct / self.num_classes)
        out = random_sampling(n, n - num_per_class * self.num_classes, rng)
        for c in range(self.num_classes):
            if c in self.class_offset:
                start, length = self.class_offset[c]
                out.extend(n + start + k for k in random_sampling(length, num_per_class, rng))
        return out

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        n = len(self.images)
        if idx < n:
            return self.dataset.pipeline(self.dataset.get_data_info(self.images[idx]))
        i, x, y = (int(v) for v in self.centroids[idx - n])
        info = self.dataset.get_data_info(i)
        info['centroid'] = (x, y)
        return self.dataset.pipeline(info)


@DATA_SAMPLERS.register_module()
class ClassUniformSampler(Sampler):

    def __init__(self, dataset, seed=None):
        self.rank, self.world_size = get_dist_info()
        self.dataset = dataset
        self.seed = sync_random_seed() if seed is None else seed
        self.size = dataset.epoch_length()
        self.num_samples = math.ceil(self.size / self.world_size)
        self.total_size = self.num_samples * self.world_size
        self.indices = self._indices_of_rank()

    def _indices_of_rank(self):
        rng = np.random.RandomState(self.seed)
        g = torch.Generator()
        g.manual_seed(self.seed)
        while True:
            items = self.dataset.epoch_indices(rng)
            items = [items[k] for k in torch.randperm(len(items), generator=g).tolist()]
            items = (items * (self.total_size // len(items) + 1))[:self.total_size]
            yield from items[self.rank:self.total_size:self.world_size]

    def __iter__(self):
        yield from self.indices

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        pass
