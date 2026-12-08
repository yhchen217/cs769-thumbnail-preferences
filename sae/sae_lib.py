"""Sparse autoencoders on image embeddings (top-k and L1 variants) + sparse feature selection for the choice model."""
import numpy as np, torch, torch.nn as nn


class SAE(nn.Module):
    def __init__(s, d, m, k=None):
        super().__init__()
        W = torch.randn(m, d); W = W / W.norm(dim=1, keepdim=True)
        s.Wd = nn.Parameter(W.clone()); s.We = nn.Parameter(W.t().clone())
        s.be = nn.Parameter(torch.zeros(m)); s.bd = nn.Parameter(torch.zeros(d)); s.k = k

    def pre(s, x):
        return (x - s.bd) @ s.We + s.be

    def enc(s, x):
        p = s.pre(x)
        if s.k:
            v, i = p.topk(s.k, dim=1)
            return torch.zeros_like(p).scatter(1, i, torch.relu(v)), p
        return torch.relu(p), p

    def dec(s, z):
        return z @ s.Wd + s.bd


def prep(X):
    """centre and scale so that the mean squared norm is 1; returns (Xn, mean, scale)"""
    mu = X.mean(0); Xc = X - mu; sc = float(np.sqrt((Xc ** 2).sum(1).mean()))
    return (Xc / sc).astype(np.float32), mu, sc


def train_sae(Xn, m, k=None, l1=None, epochs=150, bs=2048, lr=1e-3, seed=0, hold_frac=0.1, k_aux=64, verbose=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n, d = Xn.shape; hold = rng.random(n) < hold_frac
    Xt = torch.as_tensor(Xn[~hold]); Xh = torch.as_tensor(Xn[hold])
    sae = SAE(d, m, k); opt = torch.optim.Adam(sae.parameters(), lr=lr)
    steps_per = int(np.ceil(len(Xt) / bs)); last_fire = torch.zeros(m, dtype=torch.long); step = 0
    dead_after = steps_per * 5
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for b in range(steps_per):
            x = Xt[perm[b * bs:(b + 1) * bs]]
            z, p = sae.enc(x); xh = sae.dec(z); res = x - xh
            loss = (res ** 2).sum(1).mean()
            if l1:
                loss = loss + l1 * z.sum(1).mean()
            dead = (step - last_fire) > dead_after
            if k and dead.sum() > 0 and step > dead_after:   # auxiliary loss: let dead latents explain the residual
                pd_ = p.masked_fill(~dead, -1e9); ka = int(min(k_aux, int(dead.sum())))
                v, i = pd_.topk(ka, dim=1); za = torch.zeros_like(p).scatter(1, i, torch.relu(v))
                loss = loss + ((res.detach() - za @ sae.Wd) ** 2).sum(1).mean() / 32
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                sae.Wd.data = sae.Wd.data / sae.Wd.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
                last_fire[(z > 0).any(0)] = step
            step += 1
    with torch.no_grad():
        zh, _ = sae.enc(Xh); fvu_h = float(((Xh - sae.dec(zh)) ** 2).sum() / (Xh ** 2).sum())
        zt, _ = sae.enc(Xt[:20000]); fvu_t = float(((Xt[:20000] - sae.dec(zt)) ** 2).sum() / (Xt[:20000] ** 2).sum())
        Z = torch.cat([sae.enc(torch.as_tensor(Xn[i:i + 8192]))[0] for i in range(0, n, 8192)]).numpy()
    stats = {"fvu_hold": fvu_h, "fvu_train": fvu_t, "L0": float((Z > 0).sum(1).mean()), "dead": float(((Z > 0).sum(0) == 0).mean()),
             "rare": float(((Z > 0).mean(0) < 0.001).mean())}
    return sae, Z, stats


def l1_path(X, Yt, Mt, n_lam=14, ratio=0.03, iters=250):
    """FISTA for L1-penalised conditional logit. X [n,A,p] torch float32. returns (lams, W [n_lam,p])"""
    n = X.shape[0]
    g0 = ((Yt - Mt.float() / Mt.float().sum(1, keepdim=True)).unsqueeze(-1) * X).sum((0, 1))
    lmax = float(g0.abs().max()); lams = np.geomspace(lmax, lmax * ratio, n_lam)
    v = torch.randn(X.shape[2]); Xf = X.reshape(-1, X.shape[2])
    for _ in range(30):
        v = Xf.t() @ (Xf @ v); v = v / v.norm()
    L = 0.5 * float(v @ (Xf.t() @ (Xf @ v)))
    w = torch.zeros(X.shape[2]); out = []
    for lam in lams:
        zk = w.clone(); t = 1.0
        for _ in range(iters):
            p = torch.softmax((X @ zk).masked_fill(~Mt, -1e9), 1)
            grad = -((Yt - p).unsqueeze(-1) * X).sum((0, 1))
            wn = zk - grad / L; wn = torch.sign(wn) * torch.clamp(wn.abs() - lam / L, min=0)
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; zk = wn + ((t - 1) / tn) * (wn - w); w = wn; t = tn
        out.append(w.clone())
    return lams, torch.stack(out)
