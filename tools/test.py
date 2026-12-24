import argparse
import copy
import json
import math
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmengine.config import Config, DictAction
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.runner import CheckpointLoader, Runner

DATASETS = ('cityscapes', 'bdd100k', 'mapillary', 'wilddash')


def absolute(path):
    return None if path is None else osp.abspath(path)


def merge_backbone_weights(checkpoint, weights, model_keys, prefix='backbone.'):
    weights = weights.get('state_dict', weights)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    added = kept = unused = 0
    for k, v in weights.items():
        key = prefix + k
        if key not in model_keys:
            unused += 1
        elif key in state_dict:
            kept += 1
        else:
            state_dict[key] = v
            added += 1
    return added, kept, unused


class BackboneWeightsHook(Hook):

    priority = 'VERY_HIGH'

    def __init__(self, filename):
        self.filename = filename

    def after_load_checkpoint(self, runner, checkpoint):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        model_keys = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
        weights = CheckpointLoader.load_checkpoint(self.filename, map_location='cpu')
        added, kept, unused = merge_backbone_weights(checkpoint, weights, model_keys)
        if added + kept == 0:
            raise RuntimeError(f'test_backbone_checkpoint {self.filename}: no key matches a weight of model.backbone')
        runner.logger.info(f'test_backbone_checkpoint {self.filename}: {added} backbone weights added to the '
                           f'checkpoint, {kept} already in the checkpoint kept, {unused} matching no model weight')


def load_config(config, cfg_options=None, dataset='cityscapes', max_images=None):
    cfg = Config.fromfile(config)
    if cfg_options is not None:
        cfg.merge_from_dict(cfg_options)
    test_sets = cfg.get('test_sets') or {}
    if dataset not in test_sets:
        raise KeyError(f'{config}: test_sets has no entry {dataset!r} (has {sorted(test_sets)})')
    test_set = copy.deepcopy(test_sets[dataset])
    if max_images is not None:
        if max_images <= 0:
            raise ValueError(f'--max-images must be positive, got {max_images}')
        test_set['indices'] = max_images
    cfg.test_dataloader.dataset = test_set
    cfg.load_from = None
    cfg.resume = False
    return cfg


def build_runner(cfg):
    runner = Runner.from_cfg(cfg)
    backbone = cfg.get('test_backbone_checkpoint')
    if backbone:
        runner.register_hook(BackboneWeightsHook(backbone))
    return runner


def evaluate(runner, checkpoint):
    runner.call_hook('before_run')
    runner.load_checkpoint(checkpoint)
    metrics = runner.test_loop.run()
    runner.call_hook('after_run')
    per_class = None
    for metric in runner.test_loop.evaluator.metrics:
        if hasattr(metric, 'per_class_iou'):
            per_class = {k: None if math.isnan(v) else v for k, v in metric.per_class_iou.items()}
    metrics = {k: None if math.isnan(float(v)) else float(v) for k, v in metrics.items()}
    return metrics, per_class, len(runner.test_loop.dataloader.dataset)


def subset_key(cfg):
    eval_classes = cfg.get('eval_classes')
    return None if eval_classes is None else f'mIoU{len(eval_classes)}'


def report(name, metrics, images, key):
    lines = [f'{name}: mIoU {metrics.get("mIoU")} ({images} images)']
    if key is not None:
        lines.append(f'{name}: {key} {metrics.get(key)} (mean IoU over eval_classes)')
    return lines


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--dataset', default='cityscapes', choices=DATASETS)
    parser.add_argument('--max-images', type=int)
    parser.add_argument('--work-dir')
    parser.add_argument('--out')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    config, checkpoint = absolute(args.config), absolute(args.checkpoint)
    work_dir, out = absolute(args.work_dir), absolute(args.out)
    if not osp.isfile(checkpoint):
        sys.exit(f'{checkpoint} does not exist')
    os.chdir(ROOT)
    cfg = load_config(config, args.cfg_options, args.dataset, args.max_images)
    if work_dir is not None:
        cfg.work_dir = work_dir
    else:
        cfg.work_dir = osp.join('work_dirs', osp.splitext(osp.basename(config))[0] + '_test')
    runner = build_runner(cfg)
    metrics, per_class, images = evaluate(runner, checkpoint)
    key = subset_key(cfg)
    for line in report(args.dataset, metrics, images, key):
        print(line)
    if out is None:
        out = osp.abspath(osp.join(cfg.work_dir, f'{osp.splitext(osp.basename(checkpoint))[0]}_{args.dataset}.json'))
    result = dict(config=config, checkpoint=checkpoint, dataset=args.dataset, images=images,
                  eval_classes=cfg.get('eval_classes'), subset_metric=key,
                  test_backbone_checkpoint=cfg.get('test_backbone_checkpoint'), metrics=metrics,
                  per_class_iou=per_class)
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print(f'results written to {out}')


if __name__ == '__main__':
    main()
