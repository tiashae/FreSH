import argparse
import os
import os.path as osp
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

ID_TO_TRAINID = {0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255, 7: 0, 8: 1, 9: 255, 10: 255, 11: 2, 12: 3,
                 13: 4, 14: 255, 15: 255, 16: 255, 17: 5, 18: 255, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
                 26: 13, 27: 14, 28: 15, 29: 255, 30: 255, 31: 16, 32: 17, 33: 18, 34: 13, 35: 13, 36: 255, 37: 255,
                 38: 0}
LUT = np.full(65536, 255, dtype=np.uint8)
for _k, _v in ID_TO_TRAINID.items():
    LUT[_k] = _v
SINGLE_CHANNEL = ('L', 'P', 'I', 'I;16')
EXIF_ORIENTATION = 274
OUT_SUFFIX = '_labelTrainIds.png'


def convert(job):
    stem, img_path, label_path, out_path = job
    errors = []
    with Image.open(img_path) as im:
        img_size = im.size
        try:
            orientation = im.getexif().get(EXIF_ORIENTATION)
        except Exception as e:
            orientation = f'unreadable EXIF ({type(e).__name__})'
    with Image.open(label_path) as lb:
        label_size, mode = lb.size, lb.mode
        if mode not in SINGLE_CHANNEL:
            return stem, [f'label mode {mode} is not single-channel'], {}
        a = np.array(lb)
    if a.ndim != 2:
        return stem, [f'label array has shape {a.shape}'], {}
    if img_size != label_size:
        errors.append(f'image size {img_size} != label size {label_size}')
    if orientation not in (None, 1):
        errors.append(f'EXIF orientation {orientation}')
    if a.min() < 0 or a.max() > 65535:
        return stem, errors + [f'label values outside 0..65535: {a.min()}..{a.max()}'], {}
    ids, counts = np.unique(a, return_counts=True)
    if not errors:
        Image.fromarray(LUT[a.astype(np.int64)]).save(out_path)
    return stem, errors, {int(i): int(c) for i, c in zip(ids, counts)}


def parse_args():
    parser = argparse.ArgumentParser(description='WildDash 2 public labels to Cityscapes train IDs')
    parser.add_argument('wilddash_path')
    parser.add_argument('--expect', default=4256, type=int)
    parser.add_argument('--nproc', default=4, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    img_dir = osp.join(args.wilddash_path, 'images')
    label_dir = osp.join(args.wilddash_path, 'labels')
    for d in (img_dir, label_dir):
        if not osp.isdir(d):
            sys.exit(f'{d} does not exist')
    imgs = {f[:-len('.jpg')] for f in os.listdir(img_dir) if f.endswith('.jpg') and not f.startswith('.')}
    labels = {f[:-len('.png')] for f in os.listdir(label_dir)
              if f.endswith('.png') and not f.endswith(OUT_SUFFIX) and not f.startswith('.')}
    print(f'{len(imgs)} images (.jpg) in {img_dir}, {len(labels)} raw labels (.png) in {label_dir}')
    fails = []
    no_label, no_img = sorted(imgs - labels), sorted(labels - imgs)
    if no_label:
        fails.append(f'{len(no_label)} images without a label, e.g. {no_label[:5]}')
    if no_img:
        fails.append(f'{len(no_img)} labels without an image, e.g. {no_img[:5]}')
    if not imgs & labels:
        fails.append('no image-label pair')
    elif args.expect and len(imgs & labels) != args.expect:
        fails.append(f'{len(imgs & labels)} image-label pairs, expected {args.expect} '
                     f'(use --expect 0 to accept any number)')
    if fails:
        for f in fails:
            print('FAIL ' + f)
        sys.exit(1)
    jobs = [(s, osp.join(img_dir, s + '.jpg'), osp.join(label_dir, s + '.png'), osp.join(label_dir, s + OUT_SUFFIX))
            for s in sorted(imgs & labels)]
    with Pool(args.nproc) as pool:
        res = list(pool.imap(convert, jobs, chunksize=16))
    ids_all = {}
    for _, _, ids in res:
        for i, c in ids.items():
            ids_all[i] = ids_all.get(i, 0) + c
    off = sorted(i for i in ids_all if i not in ID_TO_TRAINID)
    if off:
        print(f'ids not in the table, mapped to 255: {off}')
    bad = [(s, e) for s, e, _ in res if e]
    for s, e in bad[:20]:
        print(f'FAIL {s}: {"; ".join(e)}')
    if bad:
        sys.exit(f'{len(bad)} pair(s) with errors, not written')
    print(f'{len(res)} labels *{OUT_SUFFIX} written to {label_dir}')


if __name__ == '__main__':
    main()
