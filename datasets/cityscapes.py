from mmseg.registry import DATASETS

from .base import CityscapesClassesDataset


@DATASETS.register_module()
class CityscapesTargetDataset(CityscapesClassesDataset):

    def __init__(self, img_suffix='_leftImg8bit.png', seg_map_suffix='_gtFine_labelTrainIds.png', reduce_zero_label=False, **kwargs):
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix,
                         reduce_zero_label=reduce_zero_label, **kwargs)
