"""5-fold cross-fitting over all tests for the SAE question: does adding SAE attributes to the hand variables predict better?
Attribute selection is redone inside every fold (score screen on the other four folds)."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, scipy.sparse as sp, pandas as pd
torch.set_num_threads(int(os.environ.get("NT", "3")))
from ovn import *
t0 = time.time(); CVSEED = int(os.environ.get("CVSEED", "11")); K = 5
fold = np.random.default_rng(CVSEED).integers(0, K, nv)
def pad(X):
    Xp = np.zeros((nv, 3, X.shape[1]), np.float32); Xp[g, SS.ji] = X; return Xp
Hp = pad(hand_design())
def loadZ(name):
    p = S + "sae/%s_Z.npz" % name
    return np.asarray(sp.load_npz(p).todense(), np.float32) if os.path.exists(p) else np.load(S + "sae/%s_Z.npy" % name).astype(np.float32)
D = {"sae256": "sae_siglip_raw_m256_k8_s0", "sae256diff": "sae_siglip_diff_m256_k8_s0", "sae1024": "sae_siglip_raw_m1024_k32_s0", "pca256": "pca_siglip_m256", "ica256": "ica_siglip_m256"}
ZP = {k: pad(std_c(loadZ(v))) for k, v in D.items()}
names = ["hand"] + ["hand+%s_all" % k for k in D] + ["hand+%s_top%d" % (k, n) for k in ("sae256", "sae1024", "pca256") for n in (1, 5, 20)]
LL = {n: np.zeros(nv, np.float32) for n in names}; HIT = {n: np.zeros(nv, np.float32) for n in names}; picks = {}
def put(n, eta, rows):
    r = sc(softmax(eta, M[rows]), rows); LL[n][rows] = r["lls"]; HIT[n][rows] = r["hit"]
def screen(Zp, off, rows):
    """channel-clustered score z per feature given hand-only scores `off` (out-of-fold for these rows)"""
    p = softmax(off[rows], M[rows]); r = (Y[rows] - p) * M[rows]; Zr = Zp[rows]
    zbar = (Zr * p[:, :, None]).sum(1, keepdims=True); U = ((Zr - zbar) * r[:, :, None]).sum(1)          # [n, m]
    Uc = np.zeros((nC, U.shape[1])); np.add.at(Uc, chi[rows], U); return U.sum(0) / np.sqrt((Uc ** 2).sum(0) + 1e-12)
for f in range(K):
    ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv)
    wh = fit_linear(Hp, kn, 3000); put("hand", Hp[ho] @ wh, ho)
    off = np.zeros((nv, 3), np.float32)
    for i in range(5):
        wi = fit_linear(Hp, kn & (inner != i), 3000, w0=wh); off[kn & (inner == i)] = Hp[kn & (inner == i)] @ wi
    for k in D:
        X = np.concatenate([Hp, ZP[k]], 2); w = fit_linear(X, kn, 10000); put("hand+%s_all" % k, X[ho] @ w, ho)
    for k in ("sae256", "sae1024", "pca256"):
        z = screen(ZP[k], off, kn); o = np.argsort(-np.abs(z)); picks[(f, k)] = (o[:20].tolist(), z[o[:20]].tolist())
        for n in (1, 5, 20):
            X = np.concatenate([Hp, ZP[k][:, :, o[:n]]], 2); w = fit_linear(X, kn, 3000); put("hand+%s_top%d" % (k, n), X[ho] @ w, ho)
    print("fold %d done %.0fs  top picks sae256: %s" % (f, time.time() - t0, picks[(f, "sae256")][0][:5]), flush=True)
pickle.dump({"LL": LL, "HIT": HIT, "fold": fold, "picks": picks}, open(S + "sae_cv_s%d.pkl" % CVSEED, "wb"))
mc = pickle.load(open(S + "mem_cv_s%d.pkl" % CVSEED, "rb")) if os.path.exists(S + "mem_cv_s%d.pkl" % CVSEED) else None
if mc is not None:
    LL["hand+siglip768"] = mc["LL"]["base"]; HIT["hand+siglip768"] = mc["HIT"]["base"]; print("check same hand model across scripts: %.5f vs %.5f" % (LL["hand"].mean(), mc["LL"]["hand"].mean()))
for n in LL:
    print("  %-22s ll %.4f acc %.4f" % (n, LL[n].mean(), HIT[n].mean()))
for n in LL:
    if n != "hand":
        d = boot_diff(LL["hand"], LL[n], chi, B=2000); d2 = boot_diff(HIT[n], HIT["hand"], chi, B=2000)
        print("CV  %-22s vs hand  ll gain %+.4f [%+.4f,%+.4f]  acc %+.4f [%+.4f,%+.4f]" % ((n,) + tuple(d) + tuple(d2)), flush=True)
if mc is not None:
    for n in ("hand+sae256_all", "hand+pca256_all", "hand+sae1024_all"):
        d = boot_diff(LL[n], LL["hand+siglip768"], chi, B=2000); print("CV  hand+siglip768 vs %-18s ll gain %+.4f [%+.4f,%+.4f]" % ((n,) + tuple(d)), flush=True)
print("DONE %.0fs" % (time.time() - t0))
