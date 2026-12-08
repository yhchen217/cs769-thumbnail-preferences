"""Memory models: a test's arms are scored against other tests with known outcomes.

Memory unit = one past test j: winner embedding w_j, mean loser embedding l_j, test mean c_j, direction d_j = w_j - l_j,
time distance dt_j (days, >0 = memory test is later). Under the random hold-out, memory for a test is the set of
*known* tests (train, or train+val) of the same channel / of other channels, never the test itself.
"""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from ovn import *

D_ = E.shape[1]
Ep = np.zeros((nv, M.shape[1], D_), np.float32); Ep[g, SS.ji] = E
cnt = M.sum(1, keepdims=True).astype(np.float32)
Ct = Ep.sum(1) / cnt                                           # test mean
Wt = (Ep * Y[:, :, None]).sum(1).astype(np.float32)            # winner
Lt = ((Ep * (M & (Y == 0))[:, :, None]).sum(1) / np.maximum(cnt - 1, 1)).astype(np.float32)   # mean loser
Dt = Wt - Lt
Xc = (Ep - Ct[:, None, :]) * M[:, :, None]                     # within-test centred arms
Cn = Ct / np.linalg.norm(Ct, axis=1, keepdims=True)


def own_lists(known, Lmax=128, min_gap=0.0, direction=0, perm=None):
    """nearest-in-time known tests of the same channel (or of channel perm[c] = placebo). direction: 0 both, -1 earlier only, +1 later only"""
    idx = -np.ones((nv, Lmax), np.int64); dt = np.zeros((nv, Lmax), np.float32)
    order = np.argsort(chi, kind="stable"); bounds = np.searchsorted(chi[order], np.arange(nC + 1))
    for c in range(nC):
        mem = order[bounds[c]:bounds[c + 1]]
        src = mem if perm is None else order[bounds[perm[c]]:bounds[perm[c] + 1]]
        km = src[known[src]]
        if len(km) == 0:
            continue
        tk = tday[km]
        for v in mem:
            d = tk - tday[v]; ok = (km != v) & (np.abs(d) >= min_gap)
            if direction < 0:
                ok &= d < 0
            elif direction > 0:
                ok &= d > 0
            cand = km[ok]; dd = d[ok]
            if len(cand) == 0:
                continue
            o = np.argsort(np.abs(dd))[:Lmax]; idx[v, :len(o)] = cand[o]; dt[v, :len(o)] = dd[o]
    return idx, dt


def other_lists(known, K=64, chunk=2000):
    """content-nearest known tests from OTHER channels (cosine of test-mean embeddings)"""
    kn = np.where(known)[0]; Ck = torch.as_tensor(Cn[kn]); chk = torch.as_tensor(chi[kn])
    idx = np.zeros((nv, K), np.int64); dt = np.zeros((nv, K), np.float32); sim = np.zeros((nv, K), np.float32)
    for s in range(0, nv, chunk):
        sl = slice(s, min(nv, s + chunk)); S_ = torch.as_tensor(Cn[sl]) @ Ck.T
        S_[torch.as_tensor(chi[sl])[:, None] == chk[None, :]] = -2.0
        v, i = S_.topk(K, dim=1); j = kn[i.numpy()]
        idx[sl] = j; sim[sl] = v.numpy(); dt[sl] = tday[j] - tday[sl][:, None]
    return idx, dt, sim


def content_sim(idx):
    v = idx >= 0; j = np.where(v, idx, 0)
    return (np.einsum("nd,nld->nl", Cn, Cn[j]) * v).astype(np.float32)


def base_offsets(Xp, lam=3000, seed=7):
    """cross-fitted baseline scores: A = valid for train rows (out-of-fold) and val rows; B = valid for fit rows (oof) and test rows"""
    rng = np.random.default_rng(seed); fold = rng.integers(0, 5, nv)
    offA = np.zeros((nv, M.shape[1]), np.float32); offB = offA.copy()
    w = fit_linear(Xp, tr, lam); offA[va] = Xp[va] @ w; offA[te] = Xp[te] @ w
    for f in range(5):
        w = fit_linear(Xp, tr & (fold != f), lam); offA[tr & (fold == f)] = Xp[tr & (fold == f)] @ w
    w = fit_linear(Xp, fit, lam); offB[te] = Xp[te] @ w
    for f in range(5):
        w = fit_linear(Xp, fit & (fold != f), lam); offB[fit & (fold == f)] = Xp[fit & (fold == f)] @ w
    return offA, offB


@torch.no_grad()
def hand_feature(idx, dt, h=np.inf, L=128, gamma=0.0, csim=None, chunk=1024, table=None):
    """decayed mean agreement between each arm's deviation and past winner-minus-loser directions. returns [nv, A]"""
    tab = Dt if table is None else table
    Dn = torch.as_tensor(tab / np.maximum(np.linalg.norm(tab, axis=1, keepdims=True), 1e-8))
    out = np.zeros((nv, M.shape[1]), np.float32); neff = np.zeros(nv, np.float32)
    for s in range(0, nv, chunk):
        sl = slice(s, min(nv, s + chunk)); ix = torch.as_tensor(idx[sl, :L]); valid = ix >= 0
        x = torch.as_tensor(Xc[sl]); x = x / x.norm(dim=2, keepdim=True).clamp_min(1e-8)
        cos = torch.einsum("bad,bld->bal", x, Dn[ix.clamp_min(0)])
        w = valid.float()
        if np.isfinite(h):
            w = w * torch.pow(2.0, -torch.as_tensor(np.abs(dt[sl, :L])) / h)
        if gamma:
            w = w * torch.exp(gamma * (torch.as_tensor(csim[sl, :L]) - 1.0))
        out[sl] = ((cos * w.unsqueeze(1)).sum(-1) / (w.sum(1, keepdim=True) + 1.0)).numpy(); neff[sl] = w.sum(1).numpy()
    return out * M, neff


def fit_on_offset(feats, off, rows, lam=1e-3):
    """few-parameter conditional logit on top of a fixed baseline score. feats: list of [nv,A] arrays"""
    Xp = np.stack(feats, 2).astype(np.float32)
    return fit_linear(Xp, rows, lam, offset=off), Xp


class MemNet(nn.Module):
    """U = V (fixed baseline score) + sum over memory sources of kappa * B"""
    def __init__(s, mode="dir", r=64, n_src=1, content=True, nq=8, norm=True, drop=0.1, learn_ck=False, proj="learn"):
        super().__init__()
        s.mode, s.r, s.n_src, s.content, s.norm, s.nq, s.learn_ck = mode, r, n_src, content, norm, nq, learn_ck
        if proj == "ident":            # compare in the original embedding space; only the attention scalars are learned
            s.P = nn.Identity(); s.r = D_
        else:
            s.P = nn.Linear(D_, r, bias=False); nn.init.orthogonal_(s.P.weight)
            if proj == "fixed":
                s.P.weight.requires_grad_(False)
        s.drop = nn.Dropout(drop)
        s.rho = nn.Parameter(torch.full((n_src,), -1.0)); s.beta = nn.Parameter(torch.zeros(n_src)); s.gam = nn.Parameter(torch.full((n_src,), 2.0))
        s.b0 = nn.Parameter(torch.zeros(n_src)); s.kappa = nn.Parameter(torch.full((n_src,), 0.5)); s.ltau = nn.Parameter(torch.tensor(np.log(0.1)))
        if learn_ck:
            s.Qc = nn.Linear(D_, 32, bias=False); s.Kc = nn.Linear(D_, 32, bias=False)
        if mode == "pm":
            s.Q = nn.Parameter(torch.randn(nq, r) / np.sqrt(r)); s.Wk = nn.Linear(D_, r, bias=False); s.Wv = nn.Linear(D_, r, bias=False); s.Wv2 = nn.Linear(D_, r, bias=False)

    def time_logit(s, k, dt, valid, csim, cq=None, ck=None):
        lg = -Fn.softplus(s.rho[k]) * dt.abs() / 30.0 + s.beta[k] * (dt > 0).float()
        if s.content:
            if s.learn_ck:
                lg = lg + s.gam[k] * torch.einsum("br,blr->bl", Fn.normalize(cq, dim=-1), Fn.normalize(ck, dim=-1))
            else:
                lg = lg + s.gam[k] * csim
        return lg.masked_fill(~valid, -1e9)

    def forward(s, off, x, xraw, cvec, mems, tabs):
        """x [B,A,D] centred arms, xraw [B,A,D] raw arms, cvec [B,D] test mean; mems: list of (idx, dt, csim) per source"""
        eta = off; Bsz = x.shape[0]
        for k, (idx, dt, csim) in enumerate(mems):
            valid = idx >= 0; ix = idx.clamp_min(0)
            cq = ck = None
            if s.content and s.learn_ck:
                cq = s.Qc(cvec); ck = s.Kc(tabs["C"][ix])
            tl = s.time_logit(k, dt, valid, csim, cq, ck)                              # [B,L]
            null = s.b0[k].expand(Bsz, 1)
            if s.mode == "dir":
                xp = s.P(s.drop(x)); dj = s.P(tabs["D"][ix])
                if s.norm:
                    xp = Fn.normalize(xp, dim=-1); dj = Fn.normalize(dj, dim=-1)
                a = torch.softmax(torch.cat([tl, null], 1), 1)[:, :-1]
                B_ = (torch.einsum("bar,blr->bal", xp, dj) * a.unsqueeze(1)).sum(-1)
            elif s.mode == "nw":
                xp = Fn.normalize(s.P(s.drop(xraw)), dim=-1); wj = Fn.normalize(s.P(tabs["W"][ix]), dim=-1); lj = Fn.normalize(s.P(tabs["L"][ix]), dim=-1)
                tau = torch.exp(s.ltau)
                lw = torch.einsum("bar,blr->bal", xp, wj) / tau + tl.unsqueeze(1); ll_ = torch.einsum("bar,blr->bal", xp, lj) / tau + tl.unsqueeze(1)
                a = torch.softmax(torch.cat([lw, ll_, null.unsqueeze(1).expand(-1, x.shape[1], -1)], 2), 2); L = tl.shape[1]
                B_ = a[:, :, :L].sum(-1) - a[:, :, L:2 * L].sum(-1)
            else:   # "pm": learned queries summarise the memory, arms are scored against the summaries
                kj = s.Wk(tabs["W"][ix]); vj = s.Wv(tabs["W"][ix]) - s.Wv2(tabs["L"][ix])
                lq = torch.einsum("qr,blr->bql", s.Q, kj) / np.sqrt(s.r) + tl.unsqueeze(1)
                a = torch.softmax(torch.cat([lq, null.unsqueeze(1).expand(-1, s.nq, -1)], 2), 2)[:, :, :-1]
                summ = torch.einsum("bql,blr->bqr", a, vj); xp = s.P(s.drop(x))
                sc_ = torch.einsum("bar,bqr->baq", xp, summ)
                B_ = torch.logsumexp(sc_, dim=2) - np.log(s.nq)
            eta = eta + s.kappa[k] * B_
        return eta


def train_mem(cfg, lists_fit, lists_eval, off, rows_fit, rows_eval, epochs=25, seed=0, lr=2e-3, wd=1e-3, bs=256, track=True, L=None):
    """lists_*: list over sources of (idx, dt, csim) numpy arrays [nv, Lmax]; returns (history of eval ll, best probabilities, best epoch, model)"""
    torch.manual_seed(seed); np.random.seed(seed)
    net = MemNet(n_src=len(lists_fit), **cfg)
    scal = [p for n_, p in net.named_parameters() if p.ndim <= 1 and p.requires_grad]; mats = [p for n_, p in net.named_parameters() if p.ndim > 1 and p.requires_grad]
    opt = torch.optim.AdamW([{'params': scal, 'lr': 2e-2, 'weight_decay': 0.0}] + ([{'params': mats, 'lr': lr, 'weight_decay': wd}] if mats else []))
    tabs = {k: torch.as_tensor(v) for k, v in (("D", Dt), ("W", Wt), ("L", Lt), ("C", Ct))}
    Xc_t, Ep_t, Ct_t = torch.as_tensor(Xc), torch.as_tensor(Ep), torch.as_tensor(Ct)
    Yt, Mt, offt = torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(M), torch.as_tensor(off)
    cut = (lambda a: a[:, :L]) if L else (lambda a: a)
    lf = [tuple(torch.as_tensor(cut(a)) for a in src) for src in lists_fit]; le = [tuple(torch.as_tensor(cut(a)) for a in src) for src in lists_eval]
    fi = torch.as_tensor(np.where(rows_fit)[0]); ei = torch.as_tensor(np.where(rows_eval)[0])

    def run(b, lists):
        return net(offt[b], Xc_t[b], Ep_t[b], Ct_t[b], [tuple(a[b] for a in src) for src in lists], tabs)

    def evaluate():
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(ei), 1024):
                b = ei[i:i + 1024]; outs.append(torch.softmax(run(b, le).masked_fill(~Mt[b], -1e9), 1))
        return torch.cat(outs).numpy()
    hist = []; best = (1e9, None, 0)
    for ep in range(epochs):
        net.train(); perm = fi[torch.randperm(len(fi))]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; eta = run(b, lf).masked_fill(~Mt[b], -1e9)
            loss = -(torch.log_softmax(eta, 1) * Yt[b]).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if track or ep == epochs - 1:
            p = evaluate(); l = float(-np.log(np.clip((p * Y[rows_eval]).sum(1), 1e-12, 1)).mean()); hist.append(l)
            if l < best[0]:
                best = (l, p, ep + 1)
    if not track:
        best = (hist[-1], p, epochs)
    return hist, best[1], best[2], net
