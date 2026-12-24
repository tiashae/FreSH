import argparse
import os.path as osp
import sys

import numpy as np
from cityscapesscripts.helpers.labels import labels as cityscapes_labels
from cityscapesscripts.preparation.json2labelImg import json2labelImg
from mmengine.utils import scandir, track_parallel_progress, track_progress
from PIL import Image

SOURCE_SUFFIX = {'label-ids': '_labelIds.png', 'polygons': '_polygons.json'}
OUT_SUFFIX = '_labelTrainIds.png'
LUT = np.full(256, 255, dtype=np.uint8)
for _label in cityscapes_labels:
    if 0 <= _label.id < 256 and 0 <= _label.trainId < 255:
        LUT[_label.id] = _label.trainId


def from_label_ids(file):
    label_file = file[:-len(SOURCE_SUFFIX['label-ids'])] + OUT_SUFFIX
    Image.fromarray(LUT[np.asarray(Image.open(file))]).save(label_file)
    return label_file


def from_polygons(file):
    label_file = file[:-len(SOURCE_SUFFIX['polygons'])] + OUT_SUFFIX
    json2labelImg(file, label_file, 'trainIds')
    return label_file


def parse_args():
    parser = argparse.ArgumentParser(description='Cityscapes gtFine annotations to *_gtFine_labelTrainIds.png')
    parser.add_argument('cityscapes_path')
    parser.add_argument('--gt-dir', default='gtFine')
    parser.add_argument('--splits', nargs='+', default=['val'], choices=['train', 'val', 'test'])
    parser.add_argument('--source', default='label-ids', choices=list(SOURCE_SUFFIX))
    parser.add_argument('--nproc', default=1, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    suffix = SOURCE_SUFFIX[args.source]
    gt_dir = osp.join(args.cityscapes_path, args.gt_dir)
    files = []
    for split in dict.fromkeys(args.splits):
        split_dir = osp.join(gt_dir, split)
        if not osp.isdir(split_dir):
            sys.exit(f'{split_dir} does not exist')
        found = sorted(osp.join(split_dir, f) for f in scandir(split_dir, suffix, recursive=True))
        if not found:
            sys.exit(f'no *{suffix} found in {split_dir}')
        print(f'{split}: {len(found)} files *{suffix}')
        files.extend(found)
    func = from_label_ids if args.source == 'label-ids' else from_polygons
    if args.nproc > 1:
        track_parallel_progress(func, files, args.nproc)
    else:
        track_progress(func, files)
    print(f'{len(files)} label images *{OUT_SUFFIX} written from *{suffix}')


if __name__ == '__main__':
    main()
