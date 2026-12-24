import argparse
import json
import os.path as osp
import sys

import cv2
import numpy as np
from mmengine.utils import mkdir_or_exist, scandir, track_parallel_progress, track_progress
from PIL import Image

ID_TO_TRAINID = {3: 0, 4: 1, 2: 2, 21: 3, 5: 4, 7: 5, 15: 6, 9: 7, 6: 8, 16: 9, 1: 10, 10: 11, 17: 12, 8: 13, 18: 14,
                 19: 15, 20: 16, 12: 17, 11: 18}
OUT_SUFFIX = '_labelTrainIds.png'


def convert_to_train_id(file):
    raw = cv2.imread(file, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3:
        raise ValueError(f'{file}: not a multi-channel SYNTHIA label image')
    label = raw[:, :, -1]
    label_copy = np.full(label.shape, 255, dtype=np.uint8)
    sample_class_stats = {}
    for k, v in ID_TO_TRAINID.items():
        k_mask = label == k
        label_copy[k_mask] = v
        n = int(np.sum(k_mask))
        if n > 0:
            sample_class_stats[v] = n
    new_file = file[:-len('.png')] + OUT_SUFFIX
    sample_class_stats['file'] = new_file
    Image.fromarray(label_copy).save(new_file)
    return sample_class_stats


def count_train_ids(file):
    label = np.asarray(Image.open(file))
    sample_class_stats = {}
    for v in ID_TO_TRAINID.values():
        n = int(np.sum(label == v))
        if n > 0:
            sample_class_stats[v] = n
    sample_class_stats['file'] = file
    return sample_class_stats


def save_class_stats(out_dir, sample_class_stats):
    with open(osp.join(out_dir, 'sample_class_stats.json'), 'w') as of:
        json.dump(sample_class_stats, of, indent=2)
    sample_class_stats_dict = {}
    for stats in sample_class_stats:
        stats = dict(stats)
        f = stats.pop('file')
        sample_class_stats_dict[f] = stats
    with open(osp.join(out_dir, 'sample_class_stats_dict.json'), 'w') as of:
        json.dump(sample_class_stats_dict, of, indent=2)
    samples_with_class = {}
    for file, stats in sample_class_stats_dict.items():
        for c, n in stats.items():
            samples_with_class.setdefault(c, []).append((file, n))
    with open(osp.join(out_dir, 'samples_with_class.json'), 'w') as of:
        json.dump(samples_with_class, of, indent=2)


def list_files(gt_dir, from_train_ids):
    if from_train_ids:
        suffix = tuple(f'{i}{OUT_SUFFIX}' for i in range(10))
        files = [osp.join(gt_dir, f) for f in scandir(gt_dir, suffix=suffix, recursive=True)]
        return sorted(files, key=lambda f: f[:-len(OUT_SUFFIX)] + '.png')
    suffix = tuple(f'{i}.png' for i in range(10))
    return sorted(osp.join(gt_dir, f) for f in scandir(gt_dir, suffix=suffix, recursive=True))


def parse_args():
    parser = argparse.ArgumentParser(description='SYNTHIA labels to Cityscapes train IDs and rare-class statistics')
    parser.add_argument('synthia_path')
    parser.add_argument('--gt-dir', default='GT/LABELS')
    parser.add_argument('-o', '--out-dir')
    parser.add_argument('--nproc', default=4, type=int)
    parser.add_argument('--from-train-ids', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir if args.out_dir else args.synthia_path
    gt_dir = osp.join(args.synthia_path, args.gt_dir)
    if not osp.isdir(gt_dir):
        sys.exit(f'{gt_dir} does not exist')
    files = list_files(gt_dir, args.from_train_ids)
    if not files:
        what = f'*<digit>{OUT_SUFFIX}' if args.from_train_ids else 'raw labels *<digit>.png'
        hint = '' if args.from_train_ids else f'; use --from-train-ids to read existing *{OUT_SUFFIX} files'
        sys.exit(f'no {what} found in {gt_dir}{hint}')
    mkdir_or_exist(out_dir)
    func = count_train_ids if args.from_train_ids else convert_to_train_id
    if args.nproc > 1:
        sample_class_stats = track_parallel_progress(func, files, args.nproc)
    else:
        sample_class_stats = track_progress(func, files)
    save_class_stats(out_dir, sample_class_stats)
    print(f'{len(files)} labels {"read" if args.from_train_ids else "converted"}; statistics written to {out_dir}')


if __name__ == '__main__':
    main()
