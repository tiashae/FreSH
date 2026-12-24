import torch
from mmseg.models.backbones import MixVisionTransformer
from mmseg.models.utils import nlc_to_nchw
from mmseg.registry import MODELS

from .operator import FreSHOperator


@MODELS.register_module()
class MiTFreSH(MixVisionTransformer):

    def __init__(self, fresh=None, fresh_stage=0, patch_norm_eps=None, sr_norm_eps=None, **kwargs):
        super().__init__(**kwargs)
        for layer in self.layers:
            if patch_norm_eps is not None:
                layer[0].norm.eps = patch_norm_eps
            if sr_norm_eps is not None:
                for block in layer[1]:
                    if hasattr(block.attn, 'norm'):
                        block.attn.norm.eps = sr_norm_eps
        self.fresh_stage = fresh_stage
        self.fresh = None if fresh is None else FreSHOperator(**fresh)

    def _stage(self, i, x):
        layer = self.layers[i]
        x, hw_shape = layer[0](x)
        for block in layer[1]:
            x = block(x, hw_shape)
        x = layer[2](x)
        return nlc_to_nchw(x, hw_shape)

    def forward_tap(self, x):
        for i in range(self.fresh_stage + 1):
            x = self._stage(i, x)
        return x

    def forward(self, x):
        outs = []
        for i in range(len(self.layers)):
            x = self._stage(i, x)
            if i == self.fresh_stage and self.fresh is not None and self.training:
                x = torch.cat(self.fresh(x), dim=0)
                outs = [torch.cat((o, o), dim=0) for o in outs]
            if i in self.out_indices:
                outs.append(x)
        return outs
