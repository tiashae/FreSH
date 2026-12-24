import torch


class StyleBank:

    def __init__(self, dim, capacity=2048):
        self.dim = dim
        self.capacity = capacity
        self.buf = None
        self.n = 0
        self.since_fit = 0
        self.dropped = 0

    def __len__(self):
        return min(self.n, self.capacity)

    def push(self, D):
        ok = torch.isfinite(D).all(dim=1)
        if not bool(ok.all()):
            self.dropped += int((~ok).sum())
            D = D[ok]
            if D.shape[0] == 0:
                return
        if self.buf is None:
            self.buf = torch.zeros(self.capacity, self.dim, device=D.device)
        B = D.shape[0]
        idx = (torch.arange(B, device=D.device) + self.n) % self.capacity
        self.buf[idx] = D.detach().to(self.buf.dtype)
        self.n += B
        self.since_fit += B

    def window(self):
        return self.buf[:len(self)].float()
