import torch


def descriptor_dim(channels, manipulate):
    return channels * (1 + len(manipulate))


def extract(x, masks, manipulate, eps=1e-8):
    f = x.float()
    parts = [f.mean(dim=(-2, -1))]
    P = torch.fft.fft2(f).abs() ** 2
    for b in manipulate:
        amp = (P * masks[b][None, None]).sum(dim=(-2, -1)).clamp(min=eps).sqrt()
        parts.append(amp.log())
    return torch.cat(parts, dim=1)


def apply(x, target, masks, manipulate, gain_clip=(0.1, 10.0), eps=1e-8):
    B, C = x.shape[0], x.shape[1]
    f = x.float()
    F = torch.fft.fft2(f)
    P = F.abs() ** 2
    out = f
    for j, b in enumerate(manipulate):
        mm = masks[b][None, None]
        cur = (P * mm).sum(dim=(-2, -1)).clamp(min=eps).sqrt().detach()
        tgt = target[:, (1 + j) * C:(2 + j) * C].exp()
        g = (tgt / cur).clamp(*gain_clip).view(B, C, 1, 1)
        out = out + (g - 1.0) * torch.fft.ifft2(F * mm).real
    out = out - out.mean(dim=(-2, -1), keepdim=True).detach() + target[:, :C].view(B, C, 1, 1)
    return out.to(x.dtype)
