"""(1) per-channel fine-tuning with a proper penalty grid, alone and on top of memory; (2) memory in SAE-attribute space."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, scipy.sparse as sp
torch.set_num_threads(int(os.environ.get("NT", "3")))
from mem_lib import *
Z = pickle.load(open(S + "mem_lists.pkl", "rb")); L = Z["L"]; offA = Z["offA"]; offB = Z["offB"]
t0 = time.time(); own = lambda tag: L["own" + tag]

def chan_map(Xp, off, rows, lam, W0=None, iters=60):
    X = torch.as_tensor(Xp[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); o = torch.as_tensor(off[rows]); c = torch.as_tensor(chi[rows])
    W = torch.zeros(nC, Xp.shape[2]) if W0 is None else torch.as_tensor(W0).clone(); W.requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); eta = o + torch.einsum("bad,bd->ba", X, W[c])
        loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure); return W.detach().numpy()
def run_map(name, Xp, lams, oA=offA, oB=offB, note=""):
    best = None; W = None
    for lam in sorted(lams, reverse=True):
        W = chan_map(Xp, oA, tr, lam, W); eta = oA[va] + np.einsum("bad,bd->ba", Xp[va], W[chi[va]]); l = sc(softmax(eta, M[va]), va)["ll"]
        print("   %s lam %g val ll %.4f" % (name, lam, l), flush=True)
        if best is None or l < best[0]:
            best = (l, lam, softmax(eta, M[va]), W.copy())
    W = chan_map(Xp, oB, fit, best[1], best[3]); eta = oB[te] + np.einsum("bad,bd->ba", Xp[te], W[chi[te]])
    log_result(name, "mem2", best[2], softmax(eta, M[te]), note + " per-channel weight shifts, lam=%g" % best[1]); return W
XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)
run_map("mem2_chanMAP_siglip768_v2", XSn, (300, 100, 30, 10, 5, 3))
# on top of the hand-built own-channel memory score
fA = hand_feature(own("A")[0], own("A")[1], h=90, L=128)[0]; fB = hand_feature(own("B")[0], own("B")[1], h=90, L=128)[0]
wA, XA = fit_on_offset([fA], offA, tr); wB, XB = fit_on_offset([fB], offB, fit)
oA2 = (offA + XA @ wA).astype(np.float32); oB2 = (offB + XB @ wB).astype(np.float32)
run_map("mem2_memory_h90+chanMAP_siglip768", XSn, (300, 100, 30, 10, 5, 3), oA2, oB2, "on top of own-channel memory (h=90).")
Xh = std_c(H); Hp = np.zeros((nv, 3, Xh.shape[1]), np.float32); Hp[g, SS.ji] = Xh
run_map("mem2_chanMAP_hand62", Hp, (3000, 1000, 300, 100, 30, 10), note="hand variables;")
print("chanMAP done %.0fs" % (time.time() - t0), flush=True)

# ---- memory in SAE-attribute space (256 attributes of sae_siglip_raw_m256_k8)
Zs = np.asarray(sp.load_npz(S + "sae/sae_siglip_raw_m256_k8_s0_Z.npz").todense(), np.float32)
Zb = (Zs > 0).astype(np.float32)
def tabs(X):
    Xp = np.zeros((nv, 3, X.shape[1]), np.float32); Xp[g, SS.ji] = X; c = Xp.sum(1) / cnt; Xc_ = (Xp - c[:, None, :]) * M[:, :, None]
    W = (Xp * Y[:, :, None]).sum(1); Lo = (Xp * (M & (Y == 0))[:, :, None]).sum(1) / np.maximum(cnt - 1, 1); return Xc_, (W - Lo).astype(np.float32)
@torch.no_grad()
def attr_pref(D, idx, dt, h=90, L_=128, chunk=2048):
    """decayed mean of past (winner - loser) per attribute: the channel's revealed taste for each attribute. [nv, m]"""
    out = np.zeros((nv, D.shape[1]), np.float32); Dt_ = torch.as_tensor(D)
    for s in range(0, nv, chunk):
        sl = slice(s, min(nv, s + chunk)); ix = torch.as_tensor(idx[sl, :L_]); valid = (ix >= 0).float()
        w = valid * (torch.pow(2.0, -torch.as_tensor(np.abs(dt[sl, :L_])) / h) if np.isfinite(h) else 1.0)
        out[sl] = (torch.einsum("bl,bld->bd", w, Dt_[ix.clamp_min(0)]) / (w.sum(1, keepdim=True) + 1.0)).numpy()
    return out
for nm, X in (("act", Zs / np.maximum(Zs[arm_fit].std(0), 1e-6)), ("bin", Zb)):
    Xc_, D = tabs(X)
    for h in (90, np.inf):
        PA = attr_pref(D, own("A")[0], own("A")[1], h); PB = attr_pref(D, own("B")[0], own("B")[1], h)
        # composite: one number = sum over attributes of (arm's attribute deviation x channel taste)
        cA = np.einsum("bad,bd->ba", Xc_, PA); cB = np.einsum("bad,bd->ba", Xc_, PB)
        w, Xa = fit_on_offset([cA], offA, tr); w2, Xb_ = fit_on_offset([cB], offB, fit)
        log_result("mem2_SAEattr_%s_composite_h%s" % (nm, h), "mem2", softmax(offA[va] + Xa[va] @ w, M[va]), softmax(offB[te] + Xb_[te] @ w2, M[te]), "coef %.2f" % w2[0])
        if h == 90:
            # per attribute: 256 interaction terms, ridge
            FA = Xc_ * PA[:, None, :]; FB = Xc_ * PB[:, None, :]; sd = FB[fit].reshape(-1, FB.shape[2]).std(0); sd[sd < 1e-9] = 1
            best = None; w = None
            for lam in (3000, 1000, 300, 100, 30):
                w = fit_linear(FA / sd, tr, lam, w0=w, offset=offA); p = softmax(offA[va] + (FA[va] / sd) @ w, M[va]); l = sc(p, va)["ll"]
                if best is None or l < best[0]:
                    best = (l, lam, p)
            w2 = fit_linear(FB / sd, fit, best[1], offset=offB)
            log_result("mem2_SAEattr_%s_perattr_h90" % nm, "mem2", best[2], softmax(offB[te] + (FB[te] / sd) @ w2, M[te]), "lam=%g" % best[1])
            np.save(S + "mem2_SAEattr_%s_w.npy" % nm, w2)
            # together with the embedding memory
            w3, X3 = fit_on_offset([fB, cB], offB, fit); w3a, X3a = fit_on_offset([fA, cA], offA, tr)
            log_result("mem2_embed+SAEattr_%s_h90" % nm, "mem2", softmax(offA[va] + X3a[va] @ w3a, M[va]), softmax(offB[te] + X3[te] @ w3, M[te]), "coef %.2f,%.2f" % tuple(w3))
print("DONE %.0fs" % (time.time() - t0))
