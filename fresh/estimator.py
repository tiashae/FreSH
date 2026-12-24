import torch


class GaussianEstimator:

    def __init__(self, rank=32, min_fit=1000, refit_every=500):
        self.rank = rank
        self.min_fit = min_fit
        self.refit_every = refit_every
        self.mean = None
        self.basis = None
        self.scale = None
        self.resid_sd = None
        self.failed = 0

    def ready(self, bank):
        return self.basis is not None and len(bank) >= self.min_fit

    def maybe_fit(self, bank, force=False):
        if not force and (bank.since_fit < self.refit_every or len(bank) < self.min_fit):
            return False
        return self.fit(bank)

    def fit(self, bank):
        if bank.buf is None:
            return False
        X = bank.window()
        if not torch.isfinite(X).all():
            X = X[torch.isfinite(X).all(dim=1)]
            if X.shape[0] < max(self.rank, 2):
                bank.since_fit = 0
                return False
        self.mean = X.mean(0)
        Xc = X - self.mean
        n = max(X.shape[0] - 1, 1)
        try:
            _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        except Exception:
            self.failed += 1
            bank.since_fit = 0
            return False
        k = min(self.rank, Vh.shape[0])
        self.basis = Vh[:k].contiguous()
        self.scale = (S[:k] / (n ** 0.5)).contiguous()
        R = Xc - (Xc @ self.basis.T) @ self.basis
        self.resid_sd = R.std(0)
        bank.since_fit = 0
        return True

    def sample(self, n, s=3.0):
        dev = self.mean.device
        z = torch.randn(n, self.basis.shape[0], device=dev)
        out = self.mean + s * (z * self.scale) @ self.basis
        z2 = torch.randn(n, self.mean.shape[0], device=dev)
        return out + s * z2 * self.resid_sd
