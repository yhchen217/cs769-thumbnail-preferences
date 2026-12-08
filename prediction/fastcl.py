"""Fast McFadden conditional logit (Newton) with channel-clustered sandwich SE.
Rows must be sorted so that each choice set (video) is contiguous."""
import numpy as np
from scipy import stats


class Panel:
    def __init__(self, groups, clusters, y):
        groups = np.asarray(groups)
        starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(groups)])
        self.N, self.J, self.n = len(starts), int(sizes.max()), len(groups)
        gi = np.repeat(np.arange(self.N), sizes)
        ji = np.arange(self.n) - np.repeat(starts, sizes)
        self.gi, self.ji = gi, ji
        self.mask = np.zeros((self.N, self.J), bool)
        self.mask[gi, ji] = True
        self.Y = np.zeros((self.N, self.J))
        self.Y[gi, ji] = np.asarray(y, float)
        cl = np.asarray(clusters)[starts]
        _, self.cl_idx = np.unique(cl, return_inverse=True)
        self.n_cl = int(self.cl_idx.max()) + 1
        self.ll0 = float(-np.log(sizes).sum())

    def pad(self, X):
        Xp = np.zeros((self.N, self.J, X.shape[1]))
        Xp[self.gi, self.ji] = X
        return Xp

    def fit(self, X, tol=1e-9, maxit=50):
        Xp = self.pad(np.asarray(X, float))
        K = Xp.shape[2]
        b = np.zeros(K)
        for _ in range(maxit):
            eta = Xp @ b
            eta[~self.mask] = -np.inf
            eta -= eta.max(1, keepdims=True)
            p = np.exp(eta)
            p /= p.sum(1, keepdims=True)
            r = self.Y - p
            grad = np.einsum("njk,nj->k", Xp, r)
            xbar = np.einsum("njk,nj->nk", Xp, p)
            H = np.einsum("njk,nj,njl->kl", Xp, p, Xp) - xbar.T @ xbar
            step = np.linalg.solve(H, grad)
            b = b + step
            if np.abs(step).max() < tol:
                break
        eta = Xp @ b
        eta[~self.mask] = -np.inf
        eta -= eta.max(1, keepdims=True)
        p = np.exp(eta)
        p /= p.sum(1, keepdims=True)
        llf = float(np.log((p * self.Y).sum(1)).sum())
        xbar = np.einsum("njk,nj->nk", Xp, p)
        H = np.einsum("njk,nj,njl->kl", Xp, p, Xp) - xbar.T @ xbar
        bread = np.linalg.pinv(H)
        S = np.einsum("njk,nj->nk", Xp, self.Y - p)
        Sc = np.zeros((self.n_cl, K))
        np.add.at(Sc, self.cl_idx, S)
        meat = Sc.T @ Sc * (self.n_cl / (self.n_cl - 1))
        cov = bread @ meat @ bread
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        seh = np.sqrt(np.clip(np.diag(bread), 0, None))
        return dict(b=b, cov=cov, se=se, p=2 * stats.norm.sf(np.abs(b / se)),
                    p_h=2 * stats.norm.sf(np.abs(b / seh)), llf=llf)
