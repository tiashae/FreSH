from mmseg.registry import MODELS

from models.soma.models.backbones.dino_v2 import DinoVisionTransformer
from models.soma.models.segmentors.frozen_encoder_decoder import PEFTBackboneEncoderDecoder
from train.dinov2 import FreSHMask2FormerSegmentorMixin

from .hook_dinov2 import DinoFreSHMixin


@MODELS.register_module()
class SoraDinoVisionTransformerFreSH(DinoFreSHMixin, DinoVisionTransformer):

    def __init__(self, fresh=None, style_slot_index=0, **kwargs):
        super().__init__(**kwargs)
        self._init_fresh(fresh, style_slot_index)

    def forward_features(self, x, masks=None):
        if self.fresh is None or isinstance(x, list):
            return super().forward_features(x, masks)
        return self._dino_loop(x, masks)


@MODELS.register_module()
class FreSHPEFTBackboneEncoderDecoder(FreSHMask2FormerSegmentorMixin, PEFTBackboneEncoderDecoder):
    pass
