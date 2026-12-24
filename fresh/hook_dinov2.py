import contextlib

import torch

from .operator import FreSHOperator


def tokens_to_grid(x, H, W):
    return x[:, 1:, :].permute(0, 2, 1).reshape(x.shape[0], -1, H, W).contiguous()


class DinoFreSHMixin:

    def _init_fresh(self, fresh, style_slot_index):
        self.style_slot_index = int(style_slot_index)
        self.fresh = None if fresh is None else FreSHOperator(**fresh)
        self.fresh_active = False
        if self.fresh is None:
            return
        if self.chunked_blocks:
            raise ValueError('FreSH needs block_chunks=0 so that the loop index is the block index')
        if not 0 <= self.style_slot_index < len(self.blocks):
            raise ValueError(f'style_slot_index {self.style_slot_index} outside the {len(self.blocks)} blocks')
        early = [i for i in self.out_indices if i < self.style_slot_index]
        if early:
            raise ValueError(f'out_indices {list(self.out_indices)} include blocks {early} before the FreSH slot')

    def _refine(self, x, idx):
        return x

    def _fresh_slot(self, x, hw):
        if not self.fresh_active:
            return x
        B, n_tok, C = x.shape
        H, W = int(hw[0]), int(hw[1])
        if n_tok != 1 + H * W:
            raise ValueError(f'{n_tok} tokens do not match 1 class token and {H}x{W} patches')
        grid = x[:, 1:, :].permute(0, 2, 1).reshape(B, C, H, W).contiguous()
        was_training = self.fresh.training
        self.fresh.train(True)
        try:
            styled = self.fresh(grid)[1]
        finally:
            self.fresh.train(was_training)
        styled = torch.cat([x[:, :1, :], styled.reshape(B, C, H * W).permute(0, 2, 1)], dim=1)
        return torch.cat([x, styled], dim=0)

    def _dino_loop(self, x, masks=None, to_tap=False):
        _, _, h, w = x.shape
        H, W = h // self.patch_size, w // self.patch_size
        x = self.prepare_tokens_with_masks(x, masks)
        outs = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            x = self._refine(x, idx)
            if idx == self.style_slot_index:
                if to_tap:
                    return tokens_to_grid(x, H, W)
                x = self._fresh_slot(x, (H, W))
            if idx in self.out_indices:
                outs.append(tokens_to_grid(x, H, W))
        return outs

    def forward_tap(self, x):
        return self._dino_loop(x, None, to_tap=True)


def fresh_backbones(module):
    return [m for m in module.modules() if isinstance(m, DinoFreSHMixin) and m.fresh is not None]


@contextlib.contextmanager
def fresh_styling(module):
    found = fresh_backbones(module)
    for m in found:
        m.fresh_active = True
    try:
        yield found
    finally:
        for m in found:
            m.fresh_active = False
