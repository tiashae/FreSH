import argparse
import importlib.util
import json
import os
import os.path as osp
import sys
from collections import OrderedDict

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
from mmengine.config import DictAction

_spec = importlib.util.spec_from_file_location('fresh_test_tool', osp.join(ROOT, 'tools', 'test.py'))
test_tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(test_tool)

RULE = 'highest score over the grid; a tie goes to the later iteration'
TAGS = dict(wilddash='wd', cityscapes='cs', bdd100k='bdd', mapillary='map')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('work_dir')
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--step', type=int)
    parser.add_argument('--dataset', default='wilddash', choices=test_tool.DATASETS)
    parser.add_argument('--max-images', type=int)
    parser.add_argument('--metric', default='auto', choices=['auto', 'mIoU', 'mIoU16'])
    parser.add_argument('--allow-missing', action='store_true')
    parser.add_argument('--out')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def checkpoint_grid(cfg, args):
    grid_cfg = dict(cfg.get('select_grid') or {})
    start, end, step = (getattr(args, k) if getattr(args, k) is not None else grid_cfg.get(k)
                        for k in ('start', 'end', 'step'))
    if None in (start, end, step):
        sys.exit('no checkpoint grid: the config has no complete select_grid and --start/--end/--step are not all given')
    if step <= 0 or end < start:
        sys.exit(f'invalid grid start={start} end={end} step={step}')
    return dict(start=start, end=end, step=step), list(range(start, end + 1, step))


def pick_name(config, seed, dataset):
    stem = osp.splitext(osp.basename(config))[0]
    if stem.startswith('fresh_'):
        stem = stem[len('fresh_'):]
    if stem.endswith('_gta5'):
        stem = stem[:-len('_gta5')]
    return f'{stem}_seed{seed}_{TAGS[dataset]}pick.pth'


def raw_weights(state_dict):
    return OrderedDict((k, v.detach().cpu().clone().contiguous()) for k, v in state_dict.items()
                       if not k.endswith('num_batches_tracked'))


def save_pick(checkpoint, config, dataset, work_dir):
    ckpt = torch.load(checkpoint, map_location='cpu')
    seed = (ckpt.get('meta') or {}).get('seed')
    if seed is None:
        sys.exit(f'{checkpoint} records no seed, so the picked checkpoint cannot be named')
    path = osp.join(work_dir, pick_name(config, seed, dataset))
    torch.save(raw_weights(ckpt['state_dict']), path)
    return path


def main():
    args = parse_args()
    config, work_dir, out = (test_tool.absolute(p) for p in (args.config, args.work_dir, args.out))
    os.chdir(ROOT)
    cfg = test_tool.load_config(config, args.cfg_options, args.dataset, args.max_images)
    grid_cfg, grid = checkpoint_grid(cfg, args)
    checkpoints = {it: osp.join(work_dir, f'iter_{it}.pth') for it in grid}
    missing = [it for it in grid if not osp.isfile(checkpoints[it])]
    if missing and not args.allow_missing:
        sys.exit(f'{len(missing)} of {len(grid)} checkpoints of the grid are missing: '
                 + ', '.join(checkpoints[it] for it in missing) + ' (--allow-missing skips them)')
    present = [it for it in grid if it not in missing]
    if not present:
        sys.exit(f'no checkpoint of the grid {grid_cfg} exists in {work_dir}')
    key = args.metric
    if key == 'auto':
        key = test_tool.subset_key(cfg) or 'mIoU'
    print(f'grid {grid_cfg}: {len(present)} checkpoints to evaluate on {args.dataset}'
          + (f', {len(missing)} missing and skipped' if missing else '') + f'; selection metric {key}')
    cfg.work_dir = osp.join(work_dir, f'select_{args.dataset}')
    runner = test_tool.build_runner(cfg)
    scores = []
    for it in present:
        metrics, per_class, images = test_tool.evaluate(runner, checkpoints[it])
        if key not in metrics:
            sys.exit(f'metric {key} is not in the results {sorted(metrics)}')
        scores.append(dict(iteration=it, checkpoint=checkpoints[it], score=metrics[key], images=images,
                           metrics=metrics, per_class_iou=per_class))
        print(f'iter {it}: {key} {metrics[key]} ({images} images)')
    valid = [(s['score'], s['iteration']) for s in scores if s['score'] is not None]
    if not valid:
        sys.exit(f'no checkpoint has a finite {key}')
    best_score, best_it = max(valid)
    picked = save_pick(checkpoints[best_it], config, args.dataset, work_dir)
    result = dict(config=config, work_dir=work_dir, dataset=args.dataset, metric=key, rule=RULE, grid=grid_cfg,
                  iterations=grid, missing=missing, max_images=args.max_images, scores=scores,
                  selected=dict(iteration=best_it, score=best_score, checkpoint=checkpoints[best_it], file=picked))
    if out is None:
        out = osp.join(work_dir, f'select_{args.dataset}.json')
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'selected iteration {best_it}: {key} {best_score} on {args.dataset}; saved as {picked}; '
          f'results written to {out}')


if __name__ == '__main__':
    main()
