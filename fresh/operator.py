import torch
import torch.nn as nn

from .bands import BandPartition
from .bank import StyleBank
from .descriptor import apply, descriptor_dim, extract
from .estimator import GaussianEstimator


class FreSHOperator(nn.Module):

    def __init__(self, channels=64, n_ac=4, manipulate=None, s=3.0, rank=32,
                 bank_capacity=2048, min_fit=1000, refit_every=500, gain_clip=(0.1, 10.0), eps=1e-8):
        super().__init__()
        if manipulate is None:
            manipulate = tuple(range(1, n_ac))
        self.bands = BandPartition(n_ac=n_ac)
        self.manipulate = tuple(manipulate)
        self.channels = channels
        self.s = s
        self.gain_clip = tuple(gain_clip)
        self.eps = eps
        self.bank = StyleBank(descriptor_dim(channels, self.manipulate), capacity=bank_capacity)
        self.estimator = GaussianEstimator(rank=rank, min_fit=min_fit, refit_every=refit_every)

    @property
    def ready(self):
        return self.estimator.ready(self.bank)

    def _masks(self, x):
        return self.bands.masks(x.shape[-2], x.shape[-1], x.device)

    def descriptor(self, x):
        return extract(x, self._masks(x), self.manipulate, self.eps)

    def stylise(self, x, target):
        return apply(x, target, self._masks(x), self.manipulate, self.gain_clip, self.eps)

    def forward(self, x):
        if self.training:
            self.bank.push(self.descriptor(x).detach())
            self.estimator.maybe_fit(self.bank)
        if not self.ready:
            return x, x
        target = self.estimator.sample(x.shape[0], s=self.s).detach()
        return x, self.stylise(x, target)

    @torch.no_grad()
    def fill(self, features):
        self.bank.push(self.descriptor(features))
        return features.shape[0]

    @torch.no_grad()
    def refit(self):
        return self.estimator.maybe_fit(self.bank, force=True)
