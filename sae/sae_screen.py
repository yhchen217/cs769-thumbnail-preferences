"""Feature-by-feature screen: pick features on the training tests, check them on the held-out (val+test) tests.
Channel-clustered score test of 'this feature adds to the hand-variable model'."""
import sys, os, pickle, glob
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, scipy.sparse as sp, torch
from scipy import stats
from ovn import *
torch.set_num_threads(2)
from mem_lib import base_offsets
Xh = hand_design(); Hp = np.zeros((nv, 3, Xh.shape[1]), np.float32); Hp[g, SS.ji] = Xh
offA, offB = base_offsets(Hp, 3000)                       # cross-fitted hand-only scores
off = np.where(tr[:, None], offA, 0); off[va] = offA[va]; off[te] = offB[te]
p0 = softmax(off, M); res_arm = (Y - p0)[g, SS.ji]; p0_arm = p0[g, SS.ji]
ho = va | te
def screen(Z, rows):
    """returns (coef one-step, z-stat) per feature, using tests in `rows`"""
    ra = rows[g]; Zr = Z[ra]; r = res_arm[ra]; pa = p0_arm[ra]; gv = g[ra]; _, gv = np.unique(gv, return_inverse=True); ch = chi[rows]
    nt = gv.max() + 1; G = sp.csr_matrix((np.ones(len(gv)), (gv, np.arange(len(gv)))), shape=(nt, len(gv)))
    zbar = G @ Zr.multiply(pa[:, None]) if sp.issparse(Zr) else G @ (Zr * pa[:, None])           # p-weighted mean per test
    Zc = Zr - (sp.csr_matrix(zbar)[gv] if sp.issparse(Zr) else zbar[gv])
    Zc = sp.csr_matrix(Zc) if sp.issparse(Zc) else Zc
    Uv = G @ (Zc.multiply(r[:, None]) if sp.issparse(Zc) else Zc * r[:, None]); Uv = np.asarray(Uv.todense()) if sp.issparse(Uv) else Uv
    info = np.asarray((G @ (Zc.multiply(Zc).multiply(pa[:, None]) if sp.issparse(Zc) else Zc * Zc * pa[:, None])).sum(0)).ravel()
    C = sp.csr_matrix((np.ones(nt), (pd.factorize(ch)[0], np.arange(nt)))); Uc = C @ Uv
    U = Uv.sum(0); V = (np.asarray(Uc) ** 2).sum(0)
    return U / np.maximum(info, 1e-9), U / np.sqrt(np.maximum(V, 1e-12))
def load(name):
    if name.startswith("prisma"):
        Z = sp.load_npz(S + "prisma_cls11_Z.npz").tocsc(); cols = np.load(S + "prisma_cols_top3000.npy"); return Z[:, cols].tocsr(), cols
    if os.path.exists(S + "sae/%s_Z.npz" % name):
        Z = sp.load_npz(S + "sae/%s_Z.npz" % name).tocsr(); return Z, np.arange(Z.shape[1])
    Z = np.load(S + "sae/%s_Z.npy" % name); return Z, np.arange(Z.shape[1])
out = {}
names = sys.argv[1].split(",")
print("%-34s %6s | top20 on train: same sign / p<.05 held-out | top50: same sign / p<.05 | held-out |z|>1.96 among all (chance 5%%)" % ("dictionary", "feats"))
for name in names:
    Z, cols = load(name)
    if not sp.issparse(Z):
        Z = Z / np.maximum(Z.std(0), 1e-9)
    b1, z1 = screen(Z, tr); b2, z2 = screen(Z, ho)
    ok = np.isfinite(z1) & np.isfinite(z2) & (np.abs(b1) > 0); o = np.argsort(-np.abs(np.where(ok, z1, 0)))
    def rep(n):
        s = o[:n]; same = (np.sign(z1[s]) == np.sign(z2[s])); sig = same & (np.abs(z2[s]) > 1.96); return same.sum(), sig.sum()
    s20, g20 = rep(20); s50, g50 = rep(50)
    print("%-34s %6d | %2d / %2d | %2d / %2d | %.3f   corr(z_train, z_heldout) %.3f" % (name, ok.sum(), s20, g20, s50, g50, (np.abs(z2[ok]) > 1.96).mean(), np.corrcoef(z1[ok], z2[ok])[0, 1]), flush=True)
    out[name] = {"cols": cols, "b_tr": b1, "z_tr": z1, "b_ho": b2, "z_ho": z2, "order": o}
pickle.dump(out, open(S + "sae_screen_%s.pkl" % sys.argv[2], "wb"))

def fdr_select(name, q=0.10):
    """select on fit (train+val) with Benjamini-Hochberg; confirm on test"""
    Z, cols = load(name)
    if not sp.issparse(Z):
        Z = Z / np.maximum(Z.std(0), 1e-9)
    b1, z1 = screen(Z, fit); b2, z2 = screen(Z, te); bf, zf = screen(Z, np.ones(nv, bool))
    ok = np.isfinite(z1) & (np.abs(b1) > 0); p1 = 2 * stats.norm.sf(np.abs(z1)); p1[~ok] = 1
    o = np.argsort(p1); m = ok.sum(); thr = q * (np.arange(1, len(o) + 1)) / m; passed = np.where(p1[o] <= thr)[0]
    sel = o[:passed.max() + 1] if len(passed) else np.array([], int)
    same = (np.sign(z1[sel]) == np.sign(z2[sel])); sig = same & (np.abs(z2[sel]) > 1.96)
    # combined test of the selected set on the test tests: one-sided sign-weighted sum
    comb = (np.sign(z1[sel]) * z2[sel]).sum() / np.sqrt(max(len(sel), 1))
    print("%-30s tested %d | selected at q<%.2f: %d | on test: same sign %d, individually p<.05 %d, mean signed z %.2f (naive combined z %.2f)" % (name, m, q, len(sel), same.sum(), sig.sum(), (np.sign(z1[sel]) * z2[sel]).mean() if len(sel) else np.nan, comb), flush=True)
    return {"sel": sel, "cols": cols, "z_fit": z1, "b_fit": b1, "z_te": z2, "b_te": b2, "z_all": zf, "b_all": bf}
