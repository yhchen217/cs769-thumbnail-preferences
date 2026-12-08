"""5-fold cross-fitting over all tests: every test is held out once; memory = the channel's tests in the other four folds.
Fixed settings (chosen on the main split): half-life 90 days, up to 128 memories; no tuning inside the folds."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("NT", "3")))
from mem_lib import *
t0 = time.time(); CVSEED = int(os.environ.get("CVSEED", "11")); K = 5
fold = np.random.default_rng(CVSEED).integers(0, K, nv)
Xh = hand_design(); Xb = np.zeros((nv, 3, Xh.shape[1] + 768), np.float32); Xb[g, SS.ji] = np.column_stack([Xh, (E - vmean(E)) * np.sqrt(768)])
Hp = np.ascontiguousarray(Xb[:, :, :Xh.shape[1]])
def size_perm(known):
    c = np.bincount(chi[known], minlength=nC); o = np.argsort(-c, kind="stable"); perm = np.arange(nC); perm[o] = np.roll(o, 1); return perm
names = ["hand", "base", "own_h90", "own_hinf", "own_h90_g5", "other", "placebo", "early_h90", "gap60_h90", "own+other"]
LL = {n: np.zeros(nv, np.float32) for n in names}; HIT = {n: np.zeros(nv, np.float32) for n in names}; nmem = np.zeros(nv, np.int32); coefs = []
def put(n, eta, rows):
    r = sc(softmax(eta, M[rows]), rows); LL[n][rows] = r["lls"]; HIT[n][rows] = r["hit"]
for f in range(K):
    ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv)
    wh = fit_linear(Hp, kn, 3000); put("hand", Hp[ho] @ wh, ho)
    off = np.zeros((nv, 3), np.float32); w = fit_linear(Xb, kn, 3000); off[ho] = Xb[ho] @ w
    for i in range(5):
        wi = fit_linear(Xb, kn & (inner != i), 3000, w0=w); off[kn & (inner == i)] = Xb[kn & (inner == i)] @ wi
    put("base", off[ho], ho)
    own = own_lists(kn, 128); own = own + (content_sim(own[0]),); oth = other_lists(kn, 64); plc = own_lists(kn, 128, perm=size_perm(kn)); early = own_lists(kn, 128, direction=-1); gap = own_lists(kn, 128, min_gap=60)
    nmem[ho] = (own[0] >= 0).sum(1)[ho]
    F = {"own_h90": [hand_feature(own[0], own[1], h=90)[0]], "own_hinf": [hand_feature(own[0], own[1])[0]], "own_h90_g5": [hand_feature(own[0], own[1], h=90, gamma=5, csim=own[2])[0]],
         "other": [hand_feature(oth[0], oth[1], L=16, gamma=20, csim=oth[2])[0]], "placebo": [hand_feature(plc[0], plc[1], h=90)[0]], "early_h90": [hand_feature(early[0], early[1], h=90)[0]],
         "gap60_h90": [hand_feature(gap[0], gap[1], h=90)[0]]}
    F["own+other"] = F["own_h90"] + F["other"]
    for n, fs in F.items():
        wk, Xf = fit_on_offset(fs, off, kn); put(n, off[ho] + Xf[ho] @ wk, ho); coefs.append((f, n, wk.tolist()))
    print("fold %d done %.0fs | " % (f, time.time() - t0) + "  ".join("%s %.4f" % (n, LL[n][ho].mean()) for n in names), flush=True)
pickle.dump({"LL": LL, "HIT": HIT, "fold": fold, "nmem": nmem, "coefs": coefs}, open(S + "mem_cv_s%d.pkl" % CVSEED, "wb"))
cl = chi
print("ALL %d tests, %d channels. random ll %.4f acc %.4f" % (nv, nC, np.log(sizes).mean(), (1 / sizes).mean()))
for n in names:
    print("  %-12s ll %.4f acc %.4f" % (n, LL[n].mean(), HIT[n].mean()))
for a_, b_ in (("base", "hand"), ("own_h90", "base"), ("own_hinf", "base"), ("own_h90_g5", "base"), ("other", "base"), ("placebo", "base"), ("early_h90", "base"), ("gap60_h90", "base"), ("own+other", "base"), ("own+other", "own_h90"), ("own_h90_g5", "own_h90")):
    d = boot_diff(LL[b_], LL[a_], cl, B=2000); d2 = boot_diff(HIT[a_], HIT[b_], cl, B=2000)
    print("CV  %-12s vs %-8s ll gain %+.4f [%+.4f,%+.4f]  acc %+.4f [%+.4f,%+.4f]" % ((a_, b_) + tuple(d) + tuple(d2)), flush=True)
for lo, hi in ((0, 0), (1, 3), (4, 10), (11, 30), (31, 128)):
    m = (nmem >= lo) & (nmem <= hi); d = boot_diff(LL["base"][m], LL["own_h90"][m], np.unique(chi[m], return_inverse=True)[1], B=2000); d2 = boot_diff(HIT["own_h90"][m], HIT["base"][m], np.unique(chi[m], return_inverse=True)[1], B=2000)
    print("CV by memory size %3d-%3d: n=%5d channels %4d  ll gain %+.4f [%+.4f,%+.4f]  acc %+.4f [%+.4f,%+.4f]" % ((lo, hi, m.sum(), len(set(chi[m]))) + tuple(d) + tuple(d2)), flush=True)
print("DONE %.0fs" % (time.time() - t0))
