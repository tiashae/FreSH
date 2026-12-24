import numpy as np
from mmseg.evaluation import IoUMetric
from mmseg.registry import METRICS


@METRICS.register_module()
class ClassSubsetIoUMetric(IoUMetric):

    def __init__(self, eval_classes=None, **kwargs):
        super().__init__(**kwargs)
        self.eval_classes = None if eval_classes is None else list(eval_classes)

    def compute_metrics(self, results):
        metrics = super().compute_metrics(results)
        results = tuple(zip(*results))
        total_area_intersect = sum(results[0])
        total_area_union = sum(results[1])
        iou = (total_area_intersect / total_area_union).cpu().numpy() * 100
        classes = range(len(iou)) if self.eval_classes is None else self.eval_classes
        metrics[f'mIoU{len(classes)}'] = round(float(np.nanmean(iou[list(classes)].astype(np.float64))), 2)
        self.per_class_iou = {self.dataset_meta['classes'][i]: float(iou[i]) for i in range(len(iou))}
        return metrics
