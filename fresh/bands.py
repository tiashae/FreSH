import math

import torch


class BandPartition:

    def __init__(self, n_ac=4):
        self.n_ac = n_ac
        self._cache = {}

    def n_components(self):
        return 1 + self.n_ac

    def masks(self, H, W, device, dtype=torch.float32):
        key = (H, W, str(device), str(dtype))
        if key in self._cache:
            return self._cache[key]
        fy = torch.fft.fftfreq(H, device=device)[:, None]
        fx = torch.fft.fftfreq(W, device=device)[None, :]
        r = torch.sqrt(fy ** 2 + fx ** 2)
        r = r / r.max()
        dc = torch.zeros(H, W, device=device, dtype=dtype)
        dc[0, 0] = 1.0
        ac_region = 1.0 - dc
        r0 = float(r[1, 0])
        r0 = min(max(r0, 1e-6), 0.5)
        e = torch.logspace(math.log10(r0), 0.0, self.n_ac + 1, device=device)
        e[0] = 0.0
        out = [dc]
        for b in range(self.n_ac):
            lo, hi = e[b], e[b + 1]
            m = (r >= lo) & (r < hi) if b < self.n_ac - 1 else (r >= lo) & (r <= hi)
            out.append(m.to(dtype) * ac_region)
        self._cache[key] = out
        return out
