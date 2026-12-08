"""Forward check of the stack. Fit on tests before 2025-09-15, evaluate on later tests. Channel history is 'rolling': for every test
(fit or evaluation) it uses only EARLIER tests of the same channel; all coefficients are frozen at the cut."""
os_env = __import__("os").environ; os_env["TIMESPLIT"] = "1"
from xcv import *
ho = EV; kn = ~EV; off0 = CC["off_base"][0]; inner = np.random.default_rng(100).integers(0, 5, nv); t0 = time.time()
En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9); Enp = pad(En) * M[:, :, None]
XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)
LL = {}; HIT = {}
def put(name, off):
    r = sc(softmax(off[ho], M[ho]), ho); LL[name] = r["lls"]; HIT[name] = r["hit"]
def ridge_stage(Xenc, off, lam=3000):
    new = off.copy(); w = fit_linear(Xenc, kn, lam, offset=off); new[ho] = off[ho] + Xenc[ho] @ w
    for i in range(5):
        wi = fit_linear(Xenc, kn & (inner != i), lam, offset=off, w0=w); r_ = kn & (inner == i); new[r_] = off[r_] + Xenc[r_] @ wi
    return new.astype(np.float32)
def few(cols, off):
    X = np.concatenate(cols, 2).astype(np.float32); sd = X[kn][M[kn]].std(0); sd[sd < 1e-9] = 1; X = X / sd; w = fit_linear(X, kn, 1e-3, offset=off); return (off + X @ w).astype(np.float32), w
put("base", off0)
Cp = pad((C - vmean(C)) * np.sqrt(C.shape[1])); offA = ridge_stage(Cp, off0); put("+ CLIP B/32", offA)
EXTRA = [n for n in os.environ.get("EXTRA", "").split(",") if n]; offX = offA
for n in EXTRA:
    V_ = np.load(S + n + ".npy").astype(np.float32); V_ = V_ / np.maximum(np.linalg.norm(V_, axis=1, keepdims=True), 1e-9); offX = ridge_stage(pad((V_ - vmean(V_)) * np.sqrt(V_.shape[1])), offX); put("+ " + n, offX)
# ---- rolling history: earlier tests of the same channel only
idx, dt = own_lists(np.ones(nv, bool), 128, direction=-1); nhist = (idx >= 0).sum(1)
mem = hand_feature(idx, dt, h=90)[0]; mem = mem[:, :, None] if mem.ndim == 2 else mem
mem0 = hand_feature(idx, dt, h=np.inf)[0]; mem0 = mem0[:, :, None] if mem0.ndim == 2 else mem0
order = np.lexsort((tday, chi)); first = np.r_[True, chi[order][1:] != chi[order][:-1]]; start = np.maximum.accumulate(np.where(first, np.arange(nv), 0))
def past_sum(V_):
    A_ = V_[order].astype(np.float64); cs = np.cumsum(A_, 0) - A_; out = np.zeros_like(A_); out[:] = cs - cs[start]; res = np.zeros_like(A_); res[order] = out; return res
allsum = Enp.sum(1); winsum = (Enp * Y[:, :, None]).sum(1); Sa = past_sum(allsum); Na = past_sum(M.sum(1).astype(float)[:, None])[:, 0]; Sw = past_sum(winsum); Nw = past_sum(np.ones((nv, 1)))[:, 0]
ca = Sa / np.maximum(np.linalg.norm(Sa, axis=1, keepdims=True), 1e-9); cw = Sw / np.maximum(np.linalg.norm(Sw, axis=1, keepdims=True), 1e-9)
t_all = (np.einsum("vad,vd->va", Enp, ca) * (Na > 0)[:, None] * M)[:, :, None]; t_win = (np.einsum("vad,vd->va", Enp, cw) * (Nw > 0)[:, None] * M)[:, :, None]
Wn = Wt / np.maximum(np.linalg.norm(Wt, axis=1, keepdims=True), 1e-9); Ln = Lt / np.maximum(np.linalg.norm(Lt, axis=1, keepdims=True), 1e-9); nw = np.zeros((nv, 3, 2), np.float32)
for s in range(0, nv, 1024):
    ii = idx[s:s + 1024]; ok = ii >= 0; cwn = np.einsum("vad,vjd->vaj", Enp[s:s + 1024], Wn[np.maximum(ii, 0)]); cln = np.einsum("vad,vjd->vaj", Enp[s:s + 1024], Ln[np.maximum(ii, 0)])
    cwn[~np.broadcast_to(ok[:, None, :], cwn.shape)] = -9; cln[~np.broadcast_to(ok[:, None, :], cln.shape)] = -9; any_ = ok.any(1)[:, None]; nw[s:s + 1024, :, 0] = np.where(any_, cwn.max(2), 0); nw[s:s + 1024, :, 1] = np.where(any_, cln.max(2), 0)
nw = nw * M[:, :, None]
dev_norm = np.linalg.norm(Xc, axis=2); S_ = np.einsum("vad,vbd->vab", Enp, Enp); msim = (S_.sum(2) - np.einsum("vaa->va", S_)) / np.maximum(cnt - 1, 1) * M; setf = np.stack([dev_norm, msim], 2)
print("evaluation tests %d; with at least one earlier test of the channel: %d; median history %d  (%.0fs)" % (ho.sum(), (nhist[ho] > 0).sum(), np.median(nhist[ho]), time.time() - t0), flush=True)
for tag, oS in (("SigLIP+CLIP", offX),):
    o1, w1 = few([mem], oS); put("+ memory (rolling, 90-day)", o1)
    o1b, _ = few([mem0], oS); put("+ memory (rolling, no decay)", o1b)
    o2, w2 = few([mem, t_all], oS); put("+ memory + typicality", o2)
    o3, w3 = few([mem, t_all, t_win], oS); put("+ memory + typicality + winners' centroid", o3)
    o4, w4 = few([mem, t_all, t_win, nw], oS); put("+ ... + nearest past winner/loser", o4)
    o5, w5 = few([mem, t_all, t_win, nw, setf], oS); put("+ ... + set structure", o5)
    print("   coefficients (per SD): memory %.3f, typicality %.3f, winners' centroid %.3f, nearest winner %.3f, nearest loser %.3f, deviation norm %.3f, mean sim %.3f" % tuple(w5))
    def group_map(Xp, off, rows, lam, grp, nG, iters=60):
        X = torch.as_tensor(Xp[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); o = torch.as_tensor(off[rows]); c = torch.as_tensor(grp[rows])
        W = torch.zeros(nG, Xp.shape[2], requires_grad=True); opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); eta = o + torch.einsum("bad,bd->ba", X, W[c]); loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
        opt.step(closure); return W.detach().numpy()
    for lam in (10, 30):
        W = group_map(XSn, o5, kn, lam, chi.astype(np.int64), nC); put("+ ... + channel shifts frozen at the cut (lam %g)" % lam, (o5 + np.einsum("bad,bd->ba", XSn, W[chi])).astype(np.float32))
        W = group_map(XSn, o1, kn, lam, chi.astype(np.int64), nC); put("memory + channel shifts frozen at the cut (lam %g)" % lam, (o1 + np.einsum("bad,bd->ba", XSn, W[chi])).astype(np.float32))
o1s, _ = few([mem], off0); put("base + memory (rolling, 90-day)", o1s)
cl = chi_ev
def row(n, refs=()):
    s = "%-56s ll %.4f acc %.4f" % (n, LL[n].mean(), HIT[n].mean())
    for r in refs:
        d = boot_diff(LL[r], LL[n], cl, B=2000); d2 = boot_diff(HIT[n], HIT[r], cl, B=2000); s += " | vs [%s] %+.4f [%+.4f,%+.4f] acc %+.4f [%+.4f,%+.4f]" % (r, *d, *d2)
    print(s, flush=True)
print("\n%d evaluation tests, %d channels | random ll %.4f acc %.4f" % (ho.sum(), cl.max() + 1, np.log(sizes[ho]).mean(), (1 / sizes[ho]).mean()))
last = "+ CLIP B/32" if not EXTRA else "+ " + EXTRA[-1]
row("base"); row("+ CLIP B/32", ["base"])
for n in EXTRA: row("+ " + n, ["base", "+ CLIP B/32"])
row("base + memory (rolling, 90-day)", ["base"]); row("+ memory (rolling, 90-day)", [last]); row("+ memory (rolling, no decay)", [last]); row("+ memory + typicality", ["+ memory (rolling, 90-day)"]); row("+ memory + typicality + winners' centroid", ["+ memory + typicality"])
row("+ ... + nearest past winner/loser", ["+ memory + typicality + winners' centroid"]); row("+ ... + set structure", ["+ ... + nearest past winner/loser", "+ memory (rolling, 90-day)", "base + memory (rolling, 90-day)"])
for lam in (10, 30): row("memory + channel shifts frozen at the cut (lam %g)" % lam, ["+ memory (rolling, 90-day)"]); row("+ ... + channel shifts frozen at the cut (lam %g)" % lam, ["+ ... + set structure"])
pickle.dump(dict(LL=LL, HIT=HIT), open(S + "x11_results%s.pkl" % (("_" + "_".join(EXTRA)) if EXTRA else ""), "wb"))
