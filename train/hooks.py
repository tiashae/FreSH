import copy

import torch
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner
from mmseg.registry import HOOKS


def unwrap(model):
    return model.module if is_model_wrapper(model) else model


@HOOKS.register_module()
class FreSHBankFillHook(Hook):

    priority = 'NORMAL'

    def __init__(self, num_data=2048, log_interval=500):
        self.num_data = num_data
        self.log_interval = log_interval
        self.filled = False
        self.passes = 0
        self.loader = None

    def _build_loader(self, runner):
        cfg = {k: copy.deepcopy(v) for k, v in dict(runner.cfg.train_dataloader).items()
               if k not in ('sampler', 'batch_sampler')}
        cfg['sampler'] = dict(type='DefaultSampler', shuffle=True)
        cfg['drop_last'] = True
        if not cfg.get('num_workers'):
            cfg.pop('persistent_workers', None)
        randomness = getattr(runner, '_randomness_cfg', None) or {}
        return Runner.build_dataloader(cfg, seed=runner.seed,
                                       diff_rank_seed=randomness.get('diff_rank_seed', False))

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if not self.filled:
            self.filled = True
            self._fill(runner)

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.log_interval and self.every_n_train_iters(runner, self.log_interval):
            op = unwrap(runner.model).fresh_operator()
            if op is not None:
                runner.logger.info(
                    f'FreSH: bank {len(op.bank)}/{op.bank.capacity}, ready {op.ready}, '
                    f'pushed {op.bank.n}, dropped {op.bank.dropped}, failed fits {op.estimator.failed}')

    @torch.no_grad()
    def _fill(self, runner):
        model = unwrap(runner.model)
        op = model.fresh_operator()
        if op is None:
            return
        if self.loader is None:
            self.loader = self._build_loader(runner)
        sampler = getattr(self.loader, 'sampler', None)
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(self.passes)
        self.passes += 1
        was_training = model.training
        model.eval()
        got = 0
        for data_batch in self.loader:
            data = model.data_preprocessor(data_batch, True)
            got += op.fill(model.fresh_tap(data['inputs']))
            if got >= self.num_data:
                break
        op.refit()
        model.train(was_training)
        runner.logger.info(f'FreSH: bank filled from {got} crops at iteration {runner.iter}, ready {op.ready}')
