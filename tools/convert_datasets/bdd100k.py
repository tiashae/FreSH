import argparse
import os
import os.path as osp
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

VALID = set(range(19)) | {255}
EXPECTED = dict(train=7000, val=1000)


def stems(folder, suffix):
    return {f[:-len(suffix)]: osp.join(folder, f) for f in os.listdir(folder)
            if f.endswith(suffix) and not f.startswith('.') and osp.isfile(osp.join(folder, f))}


def check_pair(job):
    stem, img_path, mask_path = job
    errors = []
    with Image.open(img_path) as im:
        img_size = im.size
    with Image.open(mask_path) as m:
        mode, mask_size = m.mode, m.size
        a = np.asarray(m)
    if mode not in ('L', 'P') or a.ndim != 2:
        errors.append(f'mask mode {mode}, array shape {a.shape}')
    if img_size != mask_size:
        errors.append(f'image size {img_size} != mask size {mask_size}')
    values = [int(v) for v in np.unique(a)]
    outside = [v for v in values if v not in VALID]
    if outside:
        errors.append(f'mask values outside 0..18 and 255: {outside[:10]}')
    return stem, values, errors


def check_split(root, split, nproc):
    img_dir = osp.join(root, 'images', '10k', split)
    mask_dir = osp.join(root, 'labels', 'sem_seg', 'masks', split)
    fails = [f'{d} does not exist' for d in (img_dir, mask_dir) if not osp.isdir(d)]
    if fails:
        return fails
    imgs, masks = stems(img_dir, '.jpg'), stems(mask_dir, '.png')
    print(f'{split}: {len(imgs)} images (.jpg) in {img_dir}, {len(masks)} masks (.png) in {mask_dir}')
    no_mask, no_img = sorted(set(imgs) - set(masks)), sorted(set(masks) - set(imgs))
    if no_mask:
        fails.append(f'{split}: {len(no_mask)} images without a mask, e.g. {no_mask[:5]}')
    if no_img:
        fails.append(f'{split}: {len(no_img)} masks without an image, e.g. {no_img[:5]}')
    pairs = sorted(set(imgs) & set(masks))
    if len(pairs) != EXPECTED[split]:
        fails.append(f'{split}: {len(pairs)} image-mask pairs, the official split has {EXPECTED[split]}')
    with Pool(nproc) as pool:
        res = pool.map(check_pair, [(s, imgs[s], masks[s]) for s in pairs], chunksize=16)
    frames = {}
    for stem, values, errors in res:
        for v in values:
            frames[v] = frames.get(v, 0) + 1
        fails.extend(f'{split} {stem}: {e}' for e in errors)
    print(f'{split}: {len(pairs)} pairs checked; frames per label value: '
          + ', '.join(f'{v}: {n}' for v, n in sorted(frames.items())))
    return fails


def parse_args():
    parser = argparse.ArgumentParser(description='Check a BDD100K 10K semantic segmentation tree (no conversion)')
    parser.add_argument('bdd_path')
    parser.add_argument('--splits', nargs='+', default=['val'], choices=['train', 'val'])
    parser.add_argument('--nproc', default=4, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    fails = []
    for split in dict.fromkeys(args.splits):
        fails.extend(check_split(args.bdd_path, split, args.nproc))
    for f in fails[:20]:
        print('FAIL ' + f)
    if fails:
        sys.exit(f'{len(fails)} problem(s)')
    print('BDD100K check passed: masks are Cityscapes train IDs, no conversion needed')


if __name__ == '__main__':
    main()
