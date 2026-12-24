import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.losses import accuracy
from mmseg.registry import MODELS
from torch.nn.modules.batchnorm import _BatchNorm


def kaiming_init_modules(*modules):
    for module in modules:
        for m in module.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, (_BatchNorm, nn.GroupNorm)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


def conv_norm_relu(in_channels, out_channels, kernel_size, norm_cfg, dilation=1, bias=False):
    padding = 0 if kernel_size == 1 else dilation
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation, bias=bias),
        build_norm_layer(norm_cfg, out_channels)[1],
        nn.ReLU(inplace=True))


def upsample(x, size, align_corners):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=align_corners)


@MODELS.register_module()
class DeepV3PlusHead(BaseDecodeHead):

    def __init__(self, aspp_dilations=(6, 12, 18), low_level_channels=48, **kwargs):
        kwargs.setdefault('init_cfg', None)
        super().__init__(input_transform='multiple_select', **kwargs)
        low_in, high_in = self.in_channels
        c = self.channels
        self.img_pooling = nn.AdaptiveAvgPool2d(1)
        self.img_conv = conv_norm_relu(high_in, c, 1, self.norm_cfg)
        self.features = nn.ModuleList(
            [conv_norm_relu(high_in, c, 1, self.norm_cfg)] +
            [conv_norm_relu(high_in, c, 3, self.norm_cfg, dilation=d) for d in aspp_dilations])
        self.bot_aspp = conv_norm_relu((2 + len(aspp_dilations)) * c, c, 1, self.norm_cfg)
        self.bot_fine = conv_norm_relu(low_in, low_level_channels, 1, self.norm_cfg)
        self.final1 = nn.Sequential(
            conv_norm_relu(low_level_channels + c, c, 3, self.norm_cfg),
            conv_norm_relu(c, c, 3, self.norm_cfg))

    def init_weights(self):
        super().init_weights()
        kaiming_init_modules(self.img_conv, self.features, self.bot_aspp, self.bot_fine, self.final1,
                             self.conv_seg)

    def forward(self, inputs):
        low_level, x = self._transform_inputs(inputs)
        out = [upsample(self.img_conv(self.img_pooling(x)), x.shape[2:], self.align_corners)]
        out.extend(f(x) for f in self.features)
        x = self.bot_aspp(torch.cat(out, dim=1))
        x = upsample(x, low_level.shape[2:], self.align_corners)
        x = self.final1(torch.cat([self.bot_fine(low_level), x], dim=1))
        return self.cls_seg(x)


@MODELS.register_module()
class DSNHead(BaseDecodeHead):

    def __init__(self, **kwargs):
        kwargs.setdefault('init_cfg', None)
        super().__init__(**kwargs)
        self.conv = conv_norm_relu(self.in_channels, self.channels, 3, self.norm_cfg, bias=True)

    def init_weights(self):
        super().init_weights()
        kaiming_init_modules(self.conv, self.conv_seg)

    def forward(self, inputs):
        return self.cls_seg(self.conv(self._transform_inputs(inputs)))

    def loss_by_feat(self, seg_logits, batch_data_samples):
        seg_label = self._stack_batch_gt(batch_data_samples).float()
        seg_label = F.interpolate(seg_label, size=seg_logits.shape[2:], mode='nearest').long().squeeze(1)
        losses_decode = self.loss_decode if isinstance(self.loss_decode, nn.ModuleList) else [self.loss_decode]
        loss = dict()
        for loss_decode in losses_decode:
            value = loss_decode(seg_logits, seg_label, weight=None, ignore_index=self.ignore_index)
            loss[loss_decode.loss_name] = loss.get(loss_decode.loss_name, 0) + value
        loss['acc_seg'] = accuracy(seg_logits, seg_label, ignore_index=self.ignore_index)
        return loss
