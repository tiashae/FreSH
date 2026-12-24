import argparse

import torch
import torch.nn.functional as F


def interpolate_patch_embed(weight, kernel):
    key = 'patch_embed.proj.weight'
    weight[key] = F.interpolate(weight[key].float(), size=(kernel, kernel), mode='bicubic', align_corners=False)


def interpolate_pos_embed(weight, crop_size, kernel):
    pos_cls, pos_tokens = weight['pos_embed'][:, :1, :], weight['pos_embed'][:, 1:, :]
    embed_dim = pos_tokens.shape[-1]
    orig_size = int(pos_tokens.shape[-2] ** 0.5)
    size = tuple(length // kernel for length in crop_size)
    resized = F.interpolate(
        pos_tokens.reshape(-1, orig_size, orig_size, embed_dim).permute(0, 3, 1, 2),
        size=size, mode='bicubic', align_corners=False)
    resized = resized.permute(0, 2, 3, 1).reshape(-1, size[0] * size[1], embed_dim)
    weight['pos_embed'] = torch.cat((pos_cls, resized), dim=1)


def split_qkv(weight):
    for kind in ('weight', 'bias'):
        for key in [name for name in weight.keys() if 'qkv' in name and kind in name]:
            q, k, v = weight[key].chunk(3, dim=0)
            if kind == 'weight' and q.shape[0] != weight[key].shape[1]:
                raise ValueError(f'{key} of shape {tuple(weight[key].shape)} is not a (3C, C) qkv weight')
            weight[key.replace('qkv', 'q')] = q
            weight[key.replace('qkv', 'k')] = k
            weight[key.replace('qkv', 'v')] = v
            del weight[key]


def convert(weight, kernel=16, height=512, width=512):
    interpolate_patch_embed(weight, kernel)
    interpolate_pos_embed(weight, (height, width), kernel)
    split_qkv(weight)
    return weight


def load(path):
    weight = torch.load(path, map_location='cpu')
    if len(weight.keys()) <= 10:
        raise KeyError(f'{path} holds {len(weight)} keys, not a DINOv2 state dict: {list(weight.keys())}')
    return weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('src')
    parser.add_argument('dst')
    parser.add_argument('--kernel', type=int, default=16)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=512)
    args = parser.parse_args()
    torch.save(convert(load(args.src), args.kernel, args.height, args.width), args.dst)


if __name__ == '__main__':
    main()
