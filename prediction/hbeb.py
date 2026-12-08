"""Hierarchical conditional logit with channel random coefficients, Laplace / EM (empirical Bayes).

utility_vi = F_vi . mu + R_vi . d_c,   d_c ~ N(0, diag(tau^2))
Channel coefficients are integrated out with a Laplace approximation (posterior mode + curvature
per channel); tau^2 is updated by EM (or held fixed); mu has a ridge prior (lam_mu).
Prediction integrates over each channel's posterior N(d_c, S_c); channels without data use the prior.
"""
import numpy as np
import torch

DT = torch.float64


def _vid_stats(F, R, Y, M, mu, d, ch, chunk=4000, need_fixed=False):
    n, A, K = R.shape
    nC = d.shape[0]
    g = torch.zeros(nC, K, dtype=DT); Hc = torch.zeros(nC, K, K, dtype=DT); ll = torch.zeros(nC, dtype=DT)
    P = F.shape[2]; gF = torch.zeros(P, dtype=DT); HF = torch.zeros(P, P, dtype=DT)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        f, r, y, m, c = F[sl], R[sl], Y[sl], M[sl], ch[sl]
        eta = f @ mu + (r * d[c].unsqueeze(1)).sum(-1)
        lp = torch.log_softmax(eta.masked_fill(~m, -1e9), 1); p = lp.exp() * m
        ll.index_add_(0, c, (lp * y).sum(1))
        g.index_add_(0, c, ((y - p).unsqueeze(-1) * r).sum(1))
        xb = (p.unsqueeze(-1) * r).sum(1)
        hv = torch.einsum("na,nak,nal->nkl", p, r, r) - xb.unsqueeze(2) * xb.unsqueeze(1)
        Hc.index_add_(0, c, hv)
        if need_fixed:
            gF += ((y - p).unsqueeze(-1) * f).sum((0, 1))
            fb = (p.unsqueeze(-1) * f).sum(1)
            HF += torch.einsum("na,nak,nal->kl", p, f, f) - fb.T @ fb
    return ll, g, Hc, gF, HF


def fit_eb(F, R, ch, Y, M, n_ch, lam_mu, tau0=0.05, iters=40, newton=2, update_tau=True, mu0=None, verbose=False):
    F = torch.as_tensor(F, dtype=DT); R = torch.as_tensor(R, dtype=DT); Y = torch.as_tensor(Y, dtype=DT)
    M = torch.as_tensor(M, dtype=torch.bool); ch = torch.as_tensor(ch, dtype=torch.long)
    K = R.shape[2]; P = F.shape[2]
    mu = torch.zeros(P, dtype=DT) if mu0 is None else torch.as_tensor(mu0, dtype=DT).clone()
    d = torch.zeros(n_ch, K, dtype=DT)
    tau2 = torch.full((K,), float(tau0) ** 2, dtype=DT) if np.isscalar(tau0) else torch.as_tensor(tau0, dtype=DT) ** 2
    has = torch.zeros(n_ch, dtype=torch.bool); has[ch.unique()] = True
    eye = torch.eye(K, dtype=DT); eyeP = torch.eye(P, dtype=DT); ml = float("nan")
    for it in range(iters):
        for _ in range(newton):
            ll, g, Hc, gF, HF = _vid_stats(F, R, Y, M, mu, d, ch, need_fixed=True)
            Hp = Hc + torch.diag(1.0 / tau2)
            d = d + torch.linalg.solve(Hp, (g - d / tau2).unsqueeze(-1)).squeeze(-1)
            mu = mu + torch.linalg.solve(HF + lam_mu * eyeP, gF - lam_mu * mu)
        ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
        Hp = Hc + torch.diag(1.0 / tau2)
        Sc = torch.linalg.inv(Hp)
        # Laplace marginal log-likelihood (channels with data)
        ml = float((ll[has] - 0.5 * (d[has] ** 2 / tau2).sum(1) - 0.5 * torch.logdet(Hp[has]) - 0.5 * torch.log(tau2).sum()).sum()
                   - 0.5 * lam_mu * (mu ** 2).sum())
        if update_tau:
            tau2 = (d[has] ** 2 + torch.diagonal(Sc[has], dim1=1, dim2=2)).mean(0).clamp_min(1e-10)
        if verbose and (it + 1) % 10 == 0:
            print("   iter %d  laplace ml %.2f  tau median %.4f max %.4f" % (it + 1, ml, float(tau2.sqrt().median()), float(tau2.sqrt().max())), flush=True)
    # final posterior at the final tau
    for _ in range(newton):
        ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
        Hp = Hc + torch.diag(1.0 / tau2)
        d = d + torch.linalg.solve(Hp, (g - d / tau2).unsqueeze(-1)).squeeze(-1)
    ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
    Hp = Hc + torch.diag(1.0 / tau2); Sc = torch.linalg.inv(Hp)
    ml = float((ll[has] - 0.5 * (d[has] ** 2 / tau2).sum(1) - 0.5 * torch.logdet(Hp[has]) - 0.5 * torch.log(tau2).sum()).sum()
               - 0.5 * lam_mu * (mu ** 2).sum())
    return {"mu": mu, "d": d, "S": Sc, "tau": tau2.sqrt(), "ml": ml}


@torch.no_grad()
def predict_eb(fit, F, R, ch, M, n_draw=200, seed=1):
    torch.manual_seed(seed)
    F = torch.as_tensor(F, dtype=DT); R = torch.as_tensor(R, dtype=DT); M = torch.as_tensor(M, dtype=torch.bool)
    ch = torch.as_tensor(ch, dtype=torch.long)
    S = 0.5 * (fit["S"] + fit["S"].transpose(1, 2))
    L = torch.linalg.cholesky(S + 1e-12 * torch.eye(S.shape[1], dtype=DT))
    base = F @ fit["mu"]; acc = torch.zeros(F.shape[0], F.shape[1], dtype=DT)
    for _ in range(n_draw):
        b = fit["d"] + (L @ torch.randn(L.shape[0], L.shape[1], 1, dtype=DT)).squeeze(-1)
        eta = base + (R * b[ch].unsqueeze(1)).sum(-1)
        acc += torch.softmax(eta.masked_fill(~M, -1e9), 1)
    return (acc / n_draw).numpy()


def fit_ml(F, R, ch, Y, M, n_ch, lam_mu, tau0=0.02, outer=15, inner=60, lr=0.05, mu0=None, groups=None, floor=1e-3, verbose=False):
    """Type-II maximum likelihood for tau: alternate (a) Newton for channel modes and mu,
    (b) gradient ascent on the Laplace marginal likelihood in log tau with modes/curvature held fixed.
    groups: optional int array [K]; variables in the same group share one tau."""
    F = torch.as_tensor(F, dtype=DT); R = torch.as_tensor(R, dtype=DT); Y = torch.as_tensor(Y, dtype=DT)
    M = torch.as_tensor(M, dtype=torch.bool); ch = torch.as_tensor(ch, dtype=torch.long)
    K = R.shape[2]; P = F.shape[2]
    grp = torch.arange(K) if groups is None else torch.as_tensor(groups, dtype=torch.long)
    G = int(grp.max()) + 1
    t0 = torch.full((K,), float(tau0), dtype=DT) if np.isscalar(tau0) else torch.as_tensor(tau0, dtype=DT)
    lt = torch.zeros(G, dtype=DT).index_add_(0, grp, torch.log(t0)) / torch.zeros(G, dtype=DT).index_add_(0, grp, torch.ones(K, dtype=DT))
    mu = torch.zeros(P, dtype=DT) if mu0 is None else torch.as_tensor(mu0, dtype=DT).clone()
    d = torch.zeros(n_ch, K, dtype=DT)
    has = torch.zeros(n_ch, dtype=torch.bool); has[ch.unique()] = True
    eyeP = torch.eye(P, dtype=DT); lfloor = float(np.log(floor))
    for it in range(outer):
        tau2 = torch.exp(2 * lt[grp])
        for _ in range(2):
            ll, g, Hc, gF, HF = _vid_stats(F, R, Y, M, mu, d, ch, need_fixed=True)
            d = d + torch.linalg.solve(Hc + torch.diag(1.0 / tau2), (g - d / tau2).unsqueeze(-1)).squeeze(-1)
            mu = mu + torch.linalg.solve(HF + lam_mu * eyeP, gF - lam_mu * mu)
        ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
        Hh, dh = Hc[has], d[has]
        ltp = lt.clone().requires_grad_(True); opt = torch.optim.Adam([ltp], lr=lr)
        for _ in range(inner):
            t2 = torch.exp(2 * ltp[grp])
            q = (-0.5 * (dh ** 2 / t2).sum(1) - 0.5 * torch.logdet(Hh + torch.diag(1.0 / t2)) - 0.5 * torch.log(t2).sum()).sum()
            opt.zero_grad(); (-q).backward(); opt.step()
            with torch.no_grad():
                ltp.clamp_(min=lfloor)
        lt = ltp.detach()
        if verbose:
            t = torch.exp(lt); print("   outer %d  tau median %.4f max %.4f  n>0.01: %d" % (it + 1, float(t.median()), float(t.max()), int((t > 0.01).sum())), flush=True)
    tau2 = torch.exp(2 * lt[grp])
    for _ in range(3):
        ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
        d = d + torch.linalg.solve(Hc + torch.diag(1.0 / tau2), (g - d / tau2).unsqueeze(-1)).squeeze(-1)
    ll, g, Hc, _, _ = _vid_stats(F, R, Y, M, mu, d, ch)
    Hp = Hc + torch.diag(1.0 / tau2); Sc = torch.linalg.inv(Hp)
    ml = float((ll[has] - 0.5 * (d[has] ** 2 / tau2).sum(1) - 0.5 * torch.logdet(Hp[has]) - 0.5 * torch.log(tau2).sum()).sum()
               - 0.5 * lam_mu * (mu ** 2).sum())
    return {"mu": mu, "d": d, "S": Sc, "tau": tau2.sqrt(), "ml": ml}
