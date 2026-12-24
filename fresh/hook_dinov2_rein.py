from mmseg.registry import MODELS

from models.rein.models.backbones.reins_dinov2 import ReinsDinoVisionTransformer

from .hook_dinov2 import DinoFreSHMixin


@MODELS.register_module()
class ReinsDinoVisionTransformerFreSH(DinoFreSHMixin, ReinsDinoVisionTransformer):

    def __init__(self, fresh=None, style_slot_index=0, **kwargs):
        super().__init__(**kwargs)
        self._init_fresh(fresh, style_slot_index)

    def _refine(self, x, idx):
        return self.reins.forward(x, idx, batch_first=True, has_cls_token=True)

    def forward_features(self, x, masks=None):
        if self.fresh is None:
            return super().forward_features(x, masks)
        return self.reins.return_auto(self._dino_loop(x, masks))
