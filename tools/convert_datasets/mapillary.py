import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
from mmengine.utils import mkdir_or_exist, track_parallel_progress, track_progress
from PIL import Image

N_LABELS = 66
OUT_SUFFIX = '_labelTrainIds.png'
FULL_TABLE = {13: 0, 24: 0, 41: 0, 2: 1, 15: 1, 17: 2, 6: 3, 3: 4, 45: 5, 47: 5, 48: 6, 50: 7, 30: 8, 29: 9, 27: 10,
              19: 11, 20: 12, 21: 12, 22: 12, 55: 13, 61: 14, 54: 15, 58: 16, 57: 17, 52: 18}
CITYSCAPES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'trafficlight', 'trafficsign', 'vegetation',
              'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle']
HALF_RULES = [
    (('trafficsign', 'front', 'back'), 'trafficsign'),
    (('onrail',), 'train'),
    (('cyclist', 'rider'), 'rider'),
    (('pole', 'streetlight'), 'pole'),
    (('curb', 'pedestrianarea'), 'sidewalk'),
    (('crosswalkplain', 'parking', 'bikelane', 'servicelane', 'lanemarking'), 'road'),
]
LAYOUTS = [('v1.2', 'config.json', osp.join('validation', 'labels')),
           ('v2.0 with v1.2 labels', 'config_v1.2.json', osp.join('validation', 'v1.2', 'labels'))]


def half_table(labels):
    train_id = {name: i for i, name in enumerate(CITYSCAPES)}
    table = []
    for label in labels:
        name = label['readable'].lower().replace(' ', '').replace('-', '')
        if name in train_id:
            table.append(train_id[name])
            continue
        for keys, target in HALF_RULES:
            if any(k in name for k in keys):
                table.append(train_id[target])
                break
        else:
            table.append(255)
    return np.asarray(table, dtype=np.uint8)


def full_label(label):
    out = np.full(label.shape, 255, dtype=np.uint8)
    for k, v in FULL_TABLE.items():
        out[label == k] = v
    return out


def convert(job):
    raw_file, img_file, full_file, half_img, half_label, table = job
    label = np.asarray(Image.open(raw_file))
    if label.ndim != 2:
        raise ValueError(f'{raw_file}: not a single-channel label image')
    if full_file is not None:
        Image.fromarray(full_label(label)).save(full_file)
    if half_img is not None:
        if int(label.max()) >= len(table):
            raise ValueError(f'{raw_file}: label ids outside 0..{len(table) - 1}')
        im = Image.open(img_file)
        w, h = im.size
        im.resize((w // 2, h // 2), resample=Image.BICUBIC).save(half_img)
        Image.fromarray(table[label]).resize((w // 2, h // 2), resample=Image.NEAREST).save(half_label)
    return raw_file


def find_layout(root):
    found = [(name, osp.join(root, cfg), osp.join(root, lab)) for name, cfg, lab in LAYOUTS
             if osp.isfile(osp.join(root, cfg)) and osp.isdir(osp.join(root, lab))]
    if len(found) != 1:
        what = 'both layouts' if found else 'no layout'
        sys.exit(f'{root}: {what} found; expected config.json and validation/labels (Vistas v1.2), '
                 f'or config_v1.2.json and validation/v1.2/labels (Vistas v2.0 package), plus validation/images')
    img_dir = osp.join(root, 'validation', 'images')
    if not osp.isdir(img_dir):
        sys.exit(f'{img_dir} does not exist')
    return found[0] + (img_dir,)


def parse_args():
    parser = argparse.ArgumentParser(description='Mapillary Vistas v1.2 validation labels to Cityscapes train IDs')
    parser.add_argument('mapillary_path')
    parser.add_argument('--outputs', nargs='+', default=['full', 'half'], choices=['full', 'half'])
    parser.add_argument('--half-dir')
    parser.add_argument('--expect', default=2000, type=int)
    parser.add_argument('--nproc', default=4, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    layout, cfg_file, label_dir, img_dir = find_layout(args.mapillary_path)
    with open(cfg_file) as f:
        labels = json.load(f)['labels']
    if len(labels) != N_LABELS:
        sys.exit(f'{cfg_file} lists {len(labels)} labels; Mapillary Vistas v1.2 has {N_LABELS}')
    ids = sorted(f[:-len('.jpg')] for f in os.listdir(img_dir)
                 if f.endswith('.jpg') and not f.startswith('.') and osp.isfile(osp.join(img_dir, f)))
    if args.expect and len(ids) != args.expect:
        sys.exit(f'{img_dir}: {len(ids)} images, expected {args.expect} (use --expect 0 to accept any number)')
    missing = [i for i in ids if not osp.isfile(osp.join(label_dir, i + '.png'))]
    if missing:
        sys.exit(f'{label_dir}: {len(missing)} images have no label <id>.png, e.g. {missing[:5]}')
    print(f'layout {layout}: {len(ids)} images in {img_dir}, labels in {label_dir}, config {cfg_file}')
    table = half_table(labels)
    if 'half' in args.outputs:
        for k, (label, t) in enumerate(zip(labels, table)):
            print(f'{k:2d} {label["readable"]} -> {t}')
    half_dir = args.half_dir if args.half_dir else osp.join(args.mapillary_path, 'half')
    if 'half' in args.outputs:
        mkdir_or_exist(osp.join(half_dir, 'val_img'))
        mkdir_or_exist(osp.join(half_dir, 'val_label'))
    jobs = []
    for i in ids:
        full_file = osp.join(label_dir, i + OUT_SUFFIX) if 'full' in args.outputs else None
        half_img = osp.join(half_dir, 'val_img', i + '.jpg') if 'half' in args.outputs else None
        half_label = osp.join(half_dir, 'val_label', i + '.png') if 'half' in args.outputs else None
        jobs.append((osp.join(label_dir, i + '.png'), osp.join(img_dir, i + '.jpg'), full_file, half_img, half_label,
                     table))
    if args.nproc > 1:
        track_parallel_progress(convert, jobs, args.nproc)
    else:
        track_progress(convert, jobs)
    if 'full' in args.outputs:
        print(f'full resolution: {len(ids)} labels <id>{OUT_SUFFIX} written to {label_dir}')
    if 'half' in args.outputs:
        print(f'half resolution: {len(ids)} images and labels written to {half_dir}/val_img and {half_dir}/val_label')


if __name__ == '__main__':
    main()
