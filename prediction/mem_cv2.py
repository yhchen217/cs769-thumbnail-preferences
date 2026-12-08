"""5-fold cross-fitting, second batch: the richer memory variants and per-channel fine-tuning, fixed settings from the main split."""
import sys, os, pickle, time
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, scipy.sparse as sp
torch.set_num_threads(int(os.environ.get("NT", "4")))
from mem_lib import *
src3 = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "mem_stage3.py")).read(); exec("def tables" + src3.split("def tables")[1].split("XS, DS = tables(E)")[0])
src4 = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "mem_stage4.py")).read(); exec("def chan_map" + src4.split("def chan_map")[1].split("def run_map")[0]); exec("def tabs" + src4.split("def tabs")[1].split("for nm, X in")[0])
t0 = time.time(); CVSEED = int(os.environ.get("CVSEED", "11")); K = 5
fold = np.random.default_rng(CVSEED).integers(0, K, nv)
Xh = hand_design(); Xb = np.zeros((nv, 3, Xh.shape[1] + 768), np.float32); Xb[g, SS.ji] = np.column_stack([Xh, (E - vmean(E)) * np.sqrt(768)])
XS, DS = tables(E); XC, DC = tables(C)
XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)
Xh62 = std_c(H); Hp62 = np.zeros((nv, 3, Xh62.shape[1]), np.float32); Hp62[g, SS.ji] = Xh62
Zs = np.asarray(sp.load_npz(S + "sae/sae_siglip_raw_m256_k8_s0_Z.npz").todense(), np.float32); Zs = Zs / np.maximum(Zs.std(0), 1e-6); ZXc, ZD = tabs(Zs)
HXc, HD = tabs(Xh62.astype(np.float32))
Tn = T / np.linalg.norm(T, axis=1, keepdims=True); Tv = Tn[SS.starts]
def title_sim(idx):
    v = idx >= 0; j = np.where(v, idx, 0); return (np.einsum("nd,nld->nl", Tv, Tv[j]) * v).astype(np.float32)
names = ["base", "own_h90", "late_h90", "multiscale", "surprise_h90", "own+clip", "img+title_sim", "sink", "chanMAP_siglip", "own_h90+chanMAP", "chanMAP_hand62", "SAEattr_mem", "HANDattr_mem", "own+SAEattr", "own+HANDattr"]
LL = {n: np.zeros(nv, np.float32) for n in names}; HIT = {n: np.zeros(nv, np.float32) for n in names}
def put(n, eta, rows):
    r = sc(softmax(eta, M[rows]), rows); LL[n][rows] = r["lls"]; HIT[n][rows] = r["hit"]
def z_(f, rows):
    return f / max(f[rows][M[rows]].std(), 1e-9)
for f in range(K):
    ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv)
    off = np.zeros((nv, 3), np.float32); w = fit_linear(Xb, kn, 3000); off[ho] = Xb[ho] @ w
    for i in range(5):
        wi = fit_linear(Xb, kn & (inner != i), 3000, w0=w); off[kn & (inner == i)] = Xb[kn & (inner == i)] @ wi
    put("base", off[ho], ho)
    own = own_lists(kn, 128); cs = content_sim(own[0]); ts = title_sim(own[0]); late = own_lists(kn, 128, direction=1); oth = other_lists(kn, 64)
    _, DSs = tables(E, off)
    fo = lambda **kw: feat(XS, DS, own[0], own[1], csim=cs, **kw)[0]
    f90 = fo(h=90); F = {"own_h90": [f90], "late_h90": [feat(XS, DS, late[0], late[1], h=90)[0]], "multiscale": [fo(h=7), f90, fo()],
                         "surprise_h90": [feat(XS, DSs, own[0], own[1], h=90)[0]], "own+clip": [f90, feat(XC, DC, own[0], own[1], h=90)[0]],
                         "img+title_sim": [fo(h=90, gamma=5), feat(XS, DS, own[0], own[1], h=90, gamma=5, csim=ts)[0]]}
    F["sink"] = [f90, fo(), fo(h=90, gamma=5), F["surprise_h90"][0], F["own+clip"][1], feat(XS, DS, oth[0], oth[1], L_=16, gamma=20, csim=oth[2])[0]]
    cz = z_(np.einsum("bad,bd->ba", ZXc, attr_pref(ZD, own[0], own[1], 90)), kn); chh = z_(np.einsum("bad,bd->ba", HXc, attr_pref(HD, own[0], own[1], 90)), kn); e90 = z_(f90, kn)
    F["SAEattr_mem"] = [cz]; F["HANDattr_mem"] = [chh]; F["own+SAEattr"] = [e90, cz]; F["own+HANDattr"] = [e90, chh]
    for n, fs in F.items():
        wk, Xf = fit_on_offset(fs, off, kn); put(n, off[ho] + Xf[ho] @ wk, ho)
        if n == "own_h90":
            off2 = (off + Xf @ wk).astype(np.float32)
    W = chan_map(XSn, off, kn, 5); put("chanMAP_siglip", off[ho] + np.einsum("bad,bd->ba", XSn[ho], W[chi[ho]]), ho)
    W = chan_map(XSn, off2, kn, 10); put("own_h90+chanMAP", off2[ho] + np.einsum("bad,bd->ba", XSn[ho], W[chi[ho]]), ho)
    W = chan_map(Hp62, off, kn, 3000); put("chanMAP_hand62", off[ho] + np.einsum("bad,bd->ba", Hp62[ho], W[chi[ho]]), ho)
    print("fold %d done %.0fs | " % (f, time.time() - t0) + "  ".join("%s %.4f" % (n, LL[n][ho].mean()) for n in names), flush=True)
pickle.dump({"LL": LL, "HIT": HIT, "fold": fold}, open(S + "mem_cv2_s%d.pkl" % CVSEED, "wb"))
for n in names:
    print("  %-18s ll %.4f acc %.4f" % (n, LL[n].mean(), HIT[n].mean()))
cmp_ = [(n, "base") for n in names if n != "base"] + [(n, "own_h90") for n in ("multiscale", "own+clip", "img+title_sim", "sink", "chanMAP_siglip", "own_h90+chanMAP", "own+SAEattr", "own+HANDattr")]
for a_, b_ in cmp_:
    d = boot_diff(LL[b_], LL[a_], chi, B=2000); d2 = boot_diff(HIT[a_], HIT[b_], chi, B=2000)
    print("CV  %-18s vs %-8s ll gain %+.4f [%+.4f,%+.4f]  acc %+.4f [%+.4f,%+.4f]" % ((a_, b_) + tuple(d) + tuple(d2)), flush=True)
print("DONE %.0fs" % (time.time() - t0))
