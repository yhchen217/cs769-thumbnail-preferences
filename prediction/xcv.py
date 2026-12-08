"""Harness for testing new information sources: 5-fold cross-fitting over all tests (same folds as before, seed 11).
Cached per fold: baseline score (hand + SigLIP ridge; out-of-fold for the known rows) and baseline + own-channel memory (h=90)."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, pandas as pd
torch.set_num_threads(int(os.environ.get("NT", "4")))
from mem_lib import *
FS = int(os.environ.get("FOLDSEED", "11")); K = 5; fold = np.random.default_rng(FS).integers(0, K, nv)
CACHE = S + ("xcv_cache.pkl" if FS == 11 else "xcv_cache_s%d.pkl" % FS)
if os.environ.get("TIMESPLIT"):                      # forward split: fit on tests before the cut, evaluate on tests after it
    K = 1; fold = np.where(tday >= pd.Timestamp("2025-09-15", tz="UTC").value / 86400e9, 0, 1); CACHE = S + "xcv_cache_time.pkl"; FS = 999
EV = fold < K; chi_ev = pd.factorize(chi[EV])[0]
def pad(X):
    Xp = np.zeros((nv, 3, X.shape[1]), np.float32); Xp[g, SS.ji] = X; return Xp
def z_(f, rows):
    return f / max(f[rows][M[rows]].std(), 1e-9)
if os.path.exists(CACHE):
    CC = pickle.load(open(CACHE, "rb"))
else:
    t0 = time.time(); Xh = hand_design(); Xb = pad(np.column_stack([Xh, (E - vmean(E)) * np.sqrt(768)]))
    CC = {"off_base": np.zeros((K, nv, 3), np.float32), "off_mem": np.zeros((K, nv, 3), np.float32), "own": [], "kappa": []}
    for f in range(K):
        ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv)
        off = np.zeros((nv, 3), np.float32); w = fit_linear(Xb, kn, 3000); off[ho] = Xb[ho] @ w
        for i in range(5):
            wi = fit_linear(Xb, kn & (inner != i), 3000, w0=w); off[kn & (inner == i)] = Xb[kn & (inner == i)] @ wi
        own = own_lists(kn, 128); f90 = hand_feature(own[0], own[1], h=90)[0]; wk, Xf = fit_on_offset([f90], off, kn)
        CC["off_base"][f] = off; CC["off_mem"][f] = off + Xf @ wk; CC["own"].append((own[0].astype(np.int32), own[1])); CC["kappa"].append(float(wk[0])); print("cache fold %d %.0fs" % (f, time.time() - t0), flush=True)
    pickle.dump(CC, open(CACHE, "wb"), protocol=4)
def ref_ll(key):
    LLr = np.zeros(nv, np.float32); HITr = np.zeros(nv, np.float32)
    for f in range(K):
        ho = fold == f; r = sc(softmax(CC[key][f][ho], M[ho]), ho); LLr[ho] = r["lls"]; HITr[ho] = r["hit"]
    return LLr, HITr
REF = {"base": ref_ll("off_base"), "mem": ref_ll("off_mem")}
RESULTS = {}
def evalblock(name, builder, lams=None, on=("base", "mem"), scale=True, quiet=False):
    """builder(f, kn, ho) -> [nv,3,k] features. lams None = (almost) unpenalised few-parameter fit; else ridge grid, every value reported."""
    out = {}
    for lam in ([None] if lams is None else lams):
        for key in on:
            LLn = np.zeros(nv, np.float32); HITn = np.zeros(nv, np.float32); ws = []
            for f in range(K):
                ho = fold == f; kn = ~ho; X = builder(f, kn, ho).astype(np.float32)
                if scale:
                    sd = X[kn][M[kn]].std(0); sd[sd < 1e-9] = 1; X = X / sd
                off = CC["off_" + key][f]; w = fit_linear(X, kn, 1e-3 if lam is None else lam, offset=off); ws.append(w)
                r = sc(softmax(off[ho] + X[ho] @ w, M[ho]), ho); LLn[ho] = r["lls"]; HITn[ho] = r["hit"]
            d = boot_diff(REF[key][0][EV], LLn[EV], chi_ev, B=1000); d2 = boot_diff(HITn[EV], REF[key][1][EV], chi_ev, B=1000)
            tag = name + ("" if lam is None else " lam=%g" % lam) + " | on " + key
            out[(lam, key)] = dict(ll=float(LLn[EV].mean()), acc=float(HITn[EV].mean()), d=tuple(map(float, d)), d2=tuple(map(float, d2)), w=np.mean(ws, 0), LL=LLn, HIT=HITn)
            if not quiet:
                extra = ("  coef " + ",".join("%.3f" % c for c in np.mean(ws, 0)[:8])) if X.shape[2] <= 8 else ""
                print("%-58s ll %.4f acc %.4f | gain %+.4f [%+.4f,%+.4f] acc %+.4f [%+.4f,%+.4f]%s" % (tag, LLn[EV].mean(), HITn[EV].mean(), d[0], d[1], d[2], d2[0], d2[1], d2[2], extra), flush=True)
    RESULTS[name] = out; return out
if __name__ == "__main__":
    print("eval tests %d | base ll %.4f acc %.4f | mem ll %.4f acc %.4f | kappa %s" % (EV.sum(), REF["base"][0][EV].mean(), REF["base"][1][EV].mean(), REF["mem"][0][EV].mean(), REF["mem"][1][EV].mean(), np.round(CC["kappa"], 2)))
