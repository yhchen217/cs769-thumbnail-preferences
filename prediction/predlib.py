"""Listwise (conditional-logit) prediction helpers. Rows sorted so each video is contiguous."""
import numpy as np


class Sets:
    """Index helper for padding arm rows into (video, slot) arrays."""

    def __init__(self, vid):
        vid = np.asarray(vid)
        self.starts = np.r_[0, np.flatnonzero(vid[1:] != vid[:-1]) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(vid)])
        self.N, self.J, self.n = len(self.starts), int(self.sizes.max()), len(vid)
        self.gi = np.repeat(np.arange(self.N), self.sizes)
        self.ji = np.arange(self.n) - np.repeat(self.starts, self.sizes)
        self.mask = np.zeros((self.N, self.J), bool)
        self.mask[self.gi, self.ji] = True

    def pad(self, a, fill=0.0):
        a = np.asarray(a)
        out = np.full((self.N, self.J) + a.shape[1:], fill, dtype=float)
        out[self.gi, self.ji] = a
        return out


def softmax(eta, mask):
    eta = np.where(mask, eta, -np.inf)
    eta = eta - eta.max(1, keepdims=True)
    p = np.exp(eta)
    return p / p.sum(1, keepdims=True)


def fit_cl(Xp, Y, mask, lam=0.0, offset=None, pen=None, b0=None, maxit=60, tol=1e-8, w=None):
    """Ridge conditional logit by Newton. Xp (N,J,K), Y (N,J) one-hot, lam scalar or (K,) vector.
    offset (N,J) fixed utility; w (N,) video weights."""
    K = Xp.shape[2]
    lamv = np.full(K, lam, float) if np.isscalar(lam) else np.asarray(lam, float)
    b = np.zeros(K) if b0 is None else b0.copy()
    off = 0.0 if offset is None else offset
    ww = np.ones(Xp.shape[0]) if w is None else w
    for _ in range(maxit):
        p = softmax(Xp @ b + off, mask)
        r = (Y - p) * ww[:, None]
        grad = np.einsum("njk,nj->k", Xp, r) - lamv * b
        pw = p * ww[:, None]
        xbar = np.einsum("njk,nj->nk", Xp, p)
        H = np.einsum("njk,nj,njl->kl", Xp, pw, Xp) - (xbar * ww[:, None]).T @ xbar + np.diag(lamv + 1e-10)
        step = np.linalg.solve(H, grad)
        b = b + step
        if np.abs(step).max() < tol:
            break
    return b


def scores(p, Y, mask):
    """accuracy (ties broken toward lower index), mean log loss, per-video arrays."""
    pw = (p * Y).sum(1)
    ll = -np.log(np.clip(pw, 1e-12, None))
    pm = np.where(mask, p, -1)
    hit = (pm.argmax(1) == Y.argmax(1)).astype(float)
    return hit.mean(), ll.mean(), hit, ll


def boot_diff(a, b, clusters, B=2000, seed=0):
    """Cluster bootstrap CI for mean(a-b) over videos, clusters = channel codes."""
    rng = np.random.default_rng(seed)
    d = a - b
    u, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=d)
    n = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(u), size=(B, len(u)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return d.mean(), np.percentile(est, 2.5), np.percentile(est, 97.5)
