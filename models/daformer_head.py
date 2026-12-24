import torch
import torch.nn as nn
from mmcv.cnn import ConvModule
from mmseg.models.decode_heads.aspp_head import ASPPModule
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.decode_heads.sep_aspp_head import DepthwiseSeparableASPPModule
from mmseg.models.utils import resize
from mmseg.registry import MODELS


class LinearEmbed(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)

    def forward(self, x):
        return self.proj(x.flatten(2).transpose(1, 2).contiguous())


class ASPPFusion(nn.Module):

    def __init__(self, in_channels, channels, sep, dilations, pool, norm_cfg, act_cfg, align_corners):
        super().__init__()
        self.align_corners = align_corners
        if pool:
            self.image_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                ConvModule(in_channels, channels, 1, norm_cfg=norm_cfg, act_cfg=act_cfg))
        else:
            self.image_pool = None
        aspp = DepthwiseSeparableASPPModule if sep else ASPPModule
        self.aspp_modules = aspp(dilations=dilations, in_channels=in_channels, channels=channels,
                                 norm_cfg=norm_cfg, conv_cfg=None, act_cfg=act_cfg)
        self.bottleneck = ConvModule((len(dilations) + int(pool)) * channels, channels, kernel_size=3,
                                     padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x):
        outs = []
        if self.image_pool is not None:
            outs.append(resize(self.image_pool(x), size=x.size()[2:], mode='bilinear',
                               align_corners=self.align_corners))
        outs.extend(self.aspp_modules(x))
        return self.bottleneck(torch.cat(outs, dim=1))


@MODELS.register_module()
class DAFormerHead(BaseDecodeHead):

    def __init__(self, embed_dims=256, fusion_cfg=None, **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        assert not self.align_corners
        if isinstance(embed_dims, int):
            embed_dims = [embed_dims] * len(self.in_index)
        self.embed_layers = nn.ModuleDict({
            str(i): LinearEmbed(c, d) for i, c, d in zip(self.in_index, self.in_channels, embed_dims)
        })
        fusion_cfg = dict(fusion_cfg)
        self.fuse_layer = ASPPFusion(sum(embed_dims), self.channels, align_corners=self.align_corners,
                                     **fusion_cfg)

    def forward(self, inputs):
        x = inputs
        n = x[-1].shape[0]
        os_size = x[0].size()[2:]
        feats = []
        for i in self.in_index:
            f = self.embed_layers[str(i)](x[i])
            f = f.permute(0, 2, 1).contiguous().reshape(n, -1, x[i].shape[2], x[i].shape[3])
            if f.size()[2:] != os_size:
                f = resize(f, size=os_size, mode='bilinear', align_corners=self.align_corners)
            feats.append(f)
        return self.cls_seg(self.fuse_layer(torch.cat(feats, dim=1)))
