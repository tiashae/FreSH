import torch
from mmseg.models.backbones import ResNet
from mmseg.registry import MODELS

from .operator import FreSHOperator


@MODELS.register_module()
class ResNetFreSH(ResNet):

    def __init__(self, fresh=None, **kwargs):
        super().__init__(**kwargs)
        self.fresh = None if fresh is None else FreSHOperator(**fresh)

    def _layer0(self, x):
        if self.deep_stem:
            x = self.stem(x)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.relu(x)
        return self.maxpool(x)

    def forward_tap(self, x):
        return self._layer0(x)

    def forward(self, x):
        x = self._layer0(x)
        if self.fresh is not None and self.training:
            x = torch.cat(self.fresh(x), dim=0)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            x = getattr(self, layer_name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
