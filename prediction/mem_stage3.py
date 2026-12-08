"""More memory variants on the main split (seed 0): multi-scale, memory-size weighting, surprise memory, title-content weighting,
CLIP-space memory, un-normalised agreement, richer baseline, per-channel fine-tuning."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("NT", "3")))
from mem_lib import *
Z = pickle.load(open(S + "mem_lists.pkl", "rb")); L = Z["L"]; offA = Z["offA"]; offB = Z["offB"]
t0 = time.time()

def tables(X, off=None):
    """padded arms, centred arms, direction table (winner - mean loser) or surprise table sum_a (y - p) x_a"""
    Xp = np.zeros((nv, M.shape[1], X.shape[1]), np.float32); Xp[g, SS.ji] = X
    c = Xp.sum(1) / cnt; Xc_ = (Xp - c[:, None, :]) * M[:, :, None]
    if off is None:
        W = (Xp * Y[:, :, None]).sum(1); Lo = (Xp * (M & (Y == 0))[:, :, None]).sum(1) / np.maximum(cnt - 1, 1); D = W - Lo
    else:
        p = softmax(off, M); D = (Xc_ * (Y - p)[:, :, None]).sum(1)
    return Xc_.astype(np.float32), D.astype(np.float32)

@torch.no_grad()
def feat(Xc_, D, idx, dt, h=np.inf, L_=128, gamma=0.0, csim=None, norm=True, chunk=1024):
    Dn = torch.as_tensor(D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-8) if norm else D)
    out = np.zeros((nv, M.shape[1]), np.float32); neff = np.zeros(nv, np.float32)
    for s in range(0, nv, chunk):
        sl = slice(s, min(nv, s + chunk)); ix = torch.as_tensor(idx[sl, :L_]); valid = ix >= 0
        x = torch.as_tensor(Xc_[sl]); x = x / x.norm(dim=2, keepdim=True).clamp_min(1e-8) if norm else x
        cos = torch.einsum("bad,bld->bal", x, Dn[ix.clamp_min(0)]); w = valid.float()
        if np.isfinite(h):
            w = w * torch.pow(2.0, -torch.as_tensor(np.abs(dt[sl, :L_])) / h)
        if gamma:
            w = w * torch.exp(gamma * (torch.as_tensor(csim[sl, :L_]) - 1.0))
        out[sl] = ((cos * w.unsqueeze(1)).sum(-1) / (w.sum(1, keepdim=True) + 1.0)).numpy(); neff[sl] = w.sum(1).numpy()
    return out * M, neff

XS, DS = tables(E); XC, DC = tables(C)
_, DSa = tables(E, offA); _, DSb = tables(E, offB)          # surprise tables (A: valid for train memories, B: for fit memories)
Tn = T / np.linalg.norm(T, axis=1, keepdims=True); Tv = Tn[SS.starts]
def title_sim(idx):
    v = idx >= 0; j = np.where(v, idx, 0); return (np.einsum("nd,nld->nl", Tv, Tv[j]) * v).astype(np.float32)
TS = {tag: title_sim(L["own" + tag][0]) for tag in "AB"}

def run(name, builder, note="", oA=None, oB=None, fam="mem2"):
    """builder(tag) -> list of [nv,A] feature arrays"""
    oA = offA if oA is None else oA; oB = offB if oB is None else oB
    fa = builder("A"); fb = builder("B")
    w, Xa = fit_on_offset(fa, oA, tr); pv = softmax(oA[va] + Xa[va] @ w, M[va])
    w2, Xb_ = fit_on_offset(fb, oB, fit); pt = softmax(oB[te] + Xb_[te] @ w2, M[te])
    return log_result(name, fam, pv, pt, note + " coef " + ",".join("%.2f" % c for c in w2))

own = lambda tag: L["own" + tag]
f_dir = lambda tag, h=90, **kw: feat(XS, DS, own(tag)[0], own(tag)[1], h=h, csim=own(tag)[2], **kw)
f_sur = lambda tag, h=90, **kw: feat(XS, DSa if tag == "A" else DSb, own(tag)[0], own(tag)[1], h=h, csim=own(tag)[2], **kw)
f_clip = lambda tag, h=90, **kw: feat(XC, DC, own(tag)[0], own(tag)[1], h=h, csim=own(tag)[2], **kw)
f_oth = lambda tag: feat(XS, DS, L["oth" + tag][0], L["oth" + tag][1], h=np.inf, L_=16, gamma=20, csim=L["oth" + tag][2])

run("mem2_own_h90_check", lambda t: [f_dir(t)[0]], "same as memH_own_h90_L128")
run("mem2_own_multiscale_7_90_inf", lambda t: [f_dir(t, h)[0] for h in (7, 90, np.inf)])
run("mem2_own_multiscale_30_365", lambda t: [f_dir(t, h)[0] for h in (30, 365)])
def sized(t, h):
    f, n = f_dir(t, h); return [f, f * np.log1p(n)[:, None]]
run("mem2_own_h90_x_logsize", lambda t: sized(t, 90)); run("mem2_own_hinf_x_logsize", lambda t: sized(t, np.inf))
for h in (30, 90, np.inf):
    run("mem2_surprise_h%s" % h, lambda t: [f_sur(t, h)[0]], "memory weighted by what the baseline got wrong")
run("mem2_surprise_h90_unnorm", lambda t: [f_sur(t, 90, norm=False)[0]])
run("mem2_dir+surprise_h90", lambda t: [f_dir(t)[0], f_sur(t)[0]])
run("mem2_own_h90_unnorm", lambda t: [f_dir(t, norm=False)[0]], "dot product instead of cosine")
for gm in (5, 20):
    run("mem2_own_h90_titlesim_g%d" % gm, lambda t: [feat(XS, DS, own(t)[0], own(t)[1], h=90, gamma=gm, csim=TS[t])[0]], "weights by title similarity")
run("mem2_own_h90_imgsim5+titlesim5", lambda t: [f_dir(t, gamma=5)[0], feat(XS, DS, own(t)[0], own(t)[1], h=90, gamma=5, csim=TS[t])[0]])
run("mem2_clip_h90", lambda t: [f_clip(t)[0]], "memory in CLIP space")
run("mem2_siglip+clip_h90", lambda t: [f_dir(t)[0], f_clip(t)[0]])
run("mem2_sink", lambda t: [f_dir(t)[0], f_dir(t, np.inf)[0], f_dir(t, gamma=5)[0], f_sur(t)[0], f_clip(t)[0], f_oth(t)[0]], "direction h90 + hinf + content + surprise + clip + other channels")
print("hand variants done %.0fs" % (time.time() - t0), flush=True)

# ---- richer baseline: hand + siglip + clip, then memory on top
Xh = hand_design(); X2 = np.zeros((nv, 3, Xh.shape[1] + 768 + 512), np.float32)
X2[g, SS.ji] = np.column_stack([Xh, (E - vmean(E)) * np.sqrt(768), (C - vmean(C)) * np.sqrt(512)])
o2A, o2B = base_offsets(X2, 3000); pickle.dump((o2A, o2B), open(S + "mem_off2.pkl", "wb"))
log_result("V_base2", "mem2", softmax(o2A[va], M[va]), softmax(o2B[te], M[te]), "baseline 2 = hand + siglip768 + clip512 ridge (lam 3000), cross-fitted")
run("mem2_base2+own_h90", lambda t: [f_dir(t)[0]], oA=o2A, oB=o2B)
run("mem2_base2+siglip+clip_h90", lambda t: [f_dir(t)[0], f_clip(t)[0]], oA=o2A, oB=o2B)
run("mem2_base2+sink", lambda t: [f_dir(t)[0], f_dir(t, np.inf)[0], f_dir(t, gamma=5)[0], f_sur(t)[0], f_clip(t)[0], f_oth(t)[0]], oA=o2A, oB=o2B)
print("base2 done %.0fs" % (time.time() - t0), flush=True)

# ---- per-channel fine-tuning: channel-specific weight shifts in embedding space, shrunk to zero (MAP)
def chan_map(Xp, off, rows, lam, W0=None, iters=60):
    X = torch.as_tensor(Xp[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); o = torch.as_tensor(off[rows]); c = torch.as_tensor(chi[rows])
    W = torch.zeros(nC, Xp.shape[2]) if W0 is None else torch.as_tensor(W0).clone(); W.requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); eta = o + torch.einsum("bad,bd->ba", X, W[c])
        loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure); return W.detach().numpy()
def run_map(name, Xp, lams):
    best = None; W = None
    for lam in sorted(lams, reverse=True):
        W = chan_map(Xp, offA, tr, lam, W); eta = offA[va] + np.einsum("bad,bd->ba", Xp[va], W[chi[va]]); l = sc(softmax(eta, M[va]), va)["ll"]
        print("   %s lam %g val ll %.4f" % (name, lam, l), flush=True)
        if best is None or l < best[0]:
            best = (l, lam, softmax(eta, M[va]), W.copy())
    W = chan_map(Xp, offB, fit, best[1], best[3]); eta = offB[te] + np.einsum("bad,bd->ba", Xp[te], W[chi[te]])
    log_result(name, "mem2", best[2], softmax(eta, M[te]), "per-channel weight shifts, lam=%g" % best[1])
XSn = XS / np.maximum(np.linalg.norm(XS, axis=2, keepdims=True), 1e-8)
run_map("mem2_chanMAP_siglip768", XSn.astype(np.float32), (3, 1, 0.3, 0.1, 0.03, 0.01))
from sklearn.decomposition import PCA
pc = PCA(64, random_state=0).fit((E - vmean(E))[arm_fit]); P64 = (E - vmean(E)) @ pc.components_.T; P64 = P64 / P64[arm_fit].std(0)
Xp64 = np.zeros((nv, 3, 64), np.float32); Xp64[g, SS.ji] = P64
run_map("mem2_chanMAP_pca64", Xp64, (3000, 1000, 300, 100, 30, 10))
print("DONE %.0fs" % (time.time() - t0))
