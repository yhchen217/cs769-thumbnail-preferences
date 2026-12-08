"""Block 2: thumbnail-text semantics. Block 3: title/content-conditioned scoring. Block 4: niche-level (non-channel) weight shifts."""
from xcv import *
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
O = np.load(S + "ocr_mpnet.npy"); TM = np.load(S + "title_mpnet.npy"); has = np.load(S + "ocr_has.npy")
def dev(X):
    Xp = pad(X); c = Xp.sum(1) / cnt; return (Xp - c[:, None, :]) * M[:, :, None]
# ---------- 2. thumbnail text semantics
Od = dev(O) * np.sqrt(768)
evalblock("2a OCR-text vector (mpnet 768, ridge)", lambda f, kn, ho: Od, lams=(300, 1000, 3000, 10000), scale=False)
tt = (O * TM).sum(1)                                              # thumbnail text vs title, sentence-encoder cosine (0 if no text)
evalblock("2b cos(OCR text, title) + has-text", lambda f, kn, ho: pad(np.column_stack([tt, has.astype(np.float32)])) )
# memory in text space: channel's past winner-minus-loser text directions
Op = pad(O); Wo = (Op * Y[:, :, None]).sum(1); Lo = (Op * (M & (Y == 0))[:, :, None]).sum(1) / np.maximum(cnt - 1, 1); Do = Wo - Lo
Don = Do / np.maximum(np.linalg.norm(Do, axis=2 if Do.ndim == 3 else 1, keepdims=True), 1e-9); Don[np.linalg.norm(Do, axis=1) < 1e-6] = 0
Odn = dev(O); Odn = Odn / np.maximum(np.linalg.norm(Odn, axis=2, keepdims=True), 1e-9)
def textmem(f, kn, ho, h=90.0):
    idx, dt = CC["own"][f]; out = np.zeros((nv, 3), np.float32)
    for s in range(0, nv, 1024):
        ii = idx[s:s + 1024]; ok = ii >= 0; w = np.where(ok, 0.5 ** (np.abs(dt[s:s + 1024]) / h), 0).astype(np.float32)
        c = np.einsum("vad,vjd->vaj", Odn[s:s + 1024], Don[np.maximum(ii, 0)]); out[s:s + 1024] = (c * w[:, None, :]).sum(2) / (w.sum(1)[:, None] + 1)
    return out[:, :, None] * M[:, :, None]
evalblock("2c own-channel memory in OCR-text space (h=90)", textmem)
# ---------- 3. title / content conditioned scoring
Tn = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
sig_it = (En * Tn).sum(1)
evalblock("3a SigLIP image-title cosine (+ square)", lambda f, kn, ho: dev(np.column_stack([sig_it, sig_it ** 2])))
Tv = Tn[SS.starts]; TMv = TM[SS.starts]
def bilin(f, kn, ho, kt=8, ki=32, Tsrc=Tv):
    pt = PCA(kt, random_state=0).fit(Tsrc[kn]); zt = pt.transform(Tsrc); zt = zt / zt[kn].std(0)
    Xi = Xc[kn][M[kn]]; pi = PCA(ki, random_state=0).fit(Xi); zi = (Xc.reshape(-1, 768) @ pi.components_.T).reshape(nv, 3, ki); zi = zi / zi[kn][M[kn]].std(0)
    return (zi[:, :, :, None] * zt[:, None, None, :]).reshape(nv, 3, ki * kt)
for kt, ki in ((8, 32), (16, 64)):
    evalblock("3b bilinear image PCs x title PCs (%dx%d, SigLIP title)" % (ki, kt), lambda f, kn, ho, kt=kt, ki=ki: bilin(f, kn, ho, kt, ki), lams=(100, 1000, 10000), scale=False)
evalblock("3b bilinear image PCs x title PCs (32x8, mpnet title)", lambda f, kn, ho: bilin(f, kn, ho, 8, 32, TMv), lams=(100, 1000, 10000), scale=False)
# image PCs x test-mean image PCs (content-conditioned weights)
evalblock("3c bilinear image PCs x test-mean image PCs (32x8)", lambda f, kn, ho: bilin(f, kn, ho, 8, 32, Cn), lams=(100, 1000, 10000), scale=False)
# hand variables x video-level moderators
Xh = std_c(H); Hp = pad(Xh)
Av = A.iloc[SS.starts]; ex = pickle.load(open(S + "ocr_txt.pkl", "rb"))
mods = np.column_stack([np.log10(np.maximum(ex["views"][SS.starts].astype(float), 1)), np.log1p(Av.duration_sec.fillna(Av.duration_sec.median()).to_numpy(float)),
                        np.log1p(np.maximum(Av.lag_h.fillna(0).to_numpy(float), 0)), Av.test_no.to_numpy(float), (sizes == 3).astype(float), (tday - tday.mean()) / 365.0])
mods = (mods - mods.mean(0)) / mods.std(0); mn = ["log views", "log duration", "log lag_h", "test_no", "3 arms", "calendar time"]
for j, n in enumerate(mn):
    evalblock("3d hand variables x %s" % n, lambda f, kn, ho, j=j: Hp * mods[:, j][:, None, None], lams=(300, 3000), scale=False, on=("mem",))
# ---------- 4. niche-level weight shifts: same fine-tuning as per-channel, but groups are content clusters, not channels
XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)
def group_map(Xp, off, rows, lam, grp, nG, iters=60):
    X = torch.as_tensor(Xp[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); o = torch.as_tensor(off[rows]); c = torch.as_tensor(grp[rows])
    W = torch.zeros(nG, Xp.shape[2], requires_grad=True); opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); eta = o + torch.einsum("bad,bd->ba", X, W[c]); loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure); return W.detach().numpy()
def run_group(name, grp_fn, lams, key="base", extra_off=None):
    for lam in lams:
        LLn = np.zeros(nv, np.float32); HITn = np.zeros(nv, np.float32); OUT = np.zeros((nv, 3), np.float32)
        for f in range(K):
            ho = fold == f; kn = ~ho; grp, nG = grp_fn(f, kn); off = CC["off_" + key][f] if extra_off is None else extra_off[f]
            W = group_map(XSn, off, kn, lam, grp, nG); eta = off[ho] + np.einsum("bad,bd->ba", XSn[ho], W[grp[ho]]); OUT[ho] = eta
            r = sc(softmax(eta, M[ho]), ho); LLn[ho] = r["lls"]; HITn[ho] = r["hit"]
        d = boot_diff(REF[key][0], LLn, chi, B=1000); d2 = boot_diff(HITn, REF[key][1], chi, B=1000)
        print("%-58s ll %.4f acc %.4f | gain vs %s %+.4f [%+.4f,%+.4f] acc %+.4f [%+.4f,%+.4f]" % (name + " lam=%g" % lam, LLn.mean(), HITn.mean(), key, d[0], d[1], d[2], d2[0], d2[1], d2[2]), flush=True)
        RESULTS[name + " lam=%g|%s" % (lam, key)] = dict(LL=LLn, HIT=HITn, d=d, d2=d2)
    return LLn, HITn
KM = {}
def km(src, k):
    def fn(f, kn):
        if (id(src), k, f) not in KM:
            m_ = KMeans(k, n_init=2, random_state=0).fit(src[kn]); KM[(id(src), k, f)] = m_.predict(src).astype(np.int64)
        return KM[(id(src), k, f)], k
    return fn
run_group("4 per-CHANNEL shifts (reference)", lambda f, kn: (chi.astype(np.int64), nC), (5,), "base")
run_group("4 per-CHANNEL shifts on memory (reference)", lambda f, kn: (chi.astype(np.int64), nC), (10,), "mem")
for k in (30, 200):
    run_group("4 niche shifts: k-means of title vector, k=%d" % k, km(TMv, k), (10, 30, 100), "base")
    run_group("4 niche shifts: k-means of test-mean image, k=%d" % k, km(Cn, k), (10, 30, 100), "base")
typ = pd.read_csv("mass22k/data/type_semantic_scored_mass.csv", usecols=["video_id", "type"]).drop_duplicates("video_id").set_index("video_id").type
tcode = pd.factorize(typ.reindex(Av.video_id.to_numpy()).fillna("NA").to_numpy())[0].astype(np.int64)
run_group("4 content-type shifts (8 types)", lambda f, kn: (tcode, int(tcode.max()) + 1), (30, 100, 300), "base")
run_group("4 niche shifts (title k=200) ON TOP of memory", km(TMv, 200), (30, 100), "mem")
pickle.dump({k: (v if "LL" in v else {kk: {a: b for a, b in vv.items() if a != "w"} for kk, vv in v.items()}) for k, v in RESULTS.items()}, open(S + "x2_results.pkl", "wb"))
