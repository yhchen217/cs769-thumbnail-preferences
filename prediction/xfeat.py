"""Block 1: set structure, channel typicality (embedding space), kernel/analog memory across all tests, time-local global memory, encoder stacking (CLIP B/32)."""
from xcv import *
En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9); print("zero-norm image vectors:", int((np.linalg.norm(E, axis=1) < 1e-6).sum())); Enp = pad(En) * M[:, :, None]
Xcn = Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-9)       # unit within-test deviation per arm
Dn = Dt / np.maximum(np.linalg.norm(Dt, axis=1, keepdims=True), 1e-9)        # unit winner-minus-loser direction per test
# ---------- A. set structure (only identified in 3-arm tests)
dev_norm = np.linalg.norm(Xc, axis=2)                                         # how far the arm is from the test mean
S_ = np.einsum("vad,vbd->vab", Enp, Enp); msim = (S_.sum(2) - np.einsum("vaa->va", S_)) / np.maximum(cnt - 1, 1) * M   # mean cosine to the other arms
def chan_centroid(kn, V_test_sum, n_test):
    """per-test leave-one-out channel sum of V over known tests (own test excluded)."""
    S_c = np.zeros((nC, V_test_sum.shape[1]), np.float64); N_c = np.zeros(nC)
    np.add.at(S_c, chi[kn], V_test_sum[kn]); np.add.at(N_c, chi[kn], n_test[kn])
    Sv = S_c[chi].copy(); Nv = N_c[chi].copy(); Sv[kn] -= V_test_sum[kn]; Nv[kn] -= n_test[kn]
    return Sv.astype(np.float32), Nv
allsum = Enp.sum(1); nar = M.sum(1).astype(float)
winsum = (Enp * Y[:, :, None]).sum(1); one = np.ones(nv)
def typ(f, kn, ho):
    Sa, Na = chan_centroid(kn, allsum, nar); Sw, Nw = chan_centroid(kn, winsum, one)
    ca = Sa / np.maximum(np.linalg.norm(Sa, axis=1, keepdims=True), 1e-9); cw = Sw / np.maximum(np.linalg.norm(Sw, axis=1, keepdims=True), 1e-9)
    t_all = np.einsum("vad,vd->va", Enp, ca) * (Na > 0)[:, None]; t_win = np.einsum("vad,vd->va", Enp, cw) * (Nw > 0)[:, None]
    # shrink by evidence: sqrt-count weighting variants
    return np.stack([t_all, t_win, t_all * np.log1p(Na)[:, None], t_win * np.log1p(Nw)[:, None]], 2) * M[:, :, None]
def nn_win(f, kn, ho):
    idx, dt = CC["own"][f]; out = np.zeros((nv, 3), np.float32); out2 = np.zeros((nv, 3), np.float32)
    Wn = Wt / np.maximum(np.linalg.norm(Wt, axis=1, keepdims=True), 1e-9); Ln = Lt / np.maximum(np.linalg.norm(Lt, axis=1, keepdims=True), 1e-9)
    for s in range(0, nv, 1024):
        ii = idx[s:s + 1024]; ok = ii >= 0; W_ = Wn[np.maximum(ii, 0)]; L_ = Ln[np.maximum(ii, 0)]
        cw = np.einsum("vad,vjd->vaj", Enp[s:s + 1024], W_); cl = np.einsum("vad,vjd->vaj", Enp[s:s + 1024], L_)
        cw[~np.broadcast_to(ok[:, None, :], cw.shape)] = -9; cl[~np.broadcast_to(ok[:, None, :], cl.shape)] = -9
        any_ = ok.any(1)[:, None]; out[s:s + 1024] = np.where(any_, cw.max(2), 0); out2[s:s + 1024] = np.where(any_, cl.max(2), 0)
    return np.stack([out, out2, out - out2], 2)[:, :, :2] * M[:, :, None]
def kern(f, kn, ho, taus=(0.05, 0.1, 0.2), topk=(20, 100)):
    ki = np.where(kn)[0]; Dk = torch.tensor(Dn[ki]); chk = torch.tensor(chi[ki]); out = np.zeros((nv, 3, len(taus) + len(topk)), np.float32)
    pos = -np.ones(nv, int); pos[ki] = np.arange(len(ki))
    for s in range(0, nv, 2000):
        q = torch.tensor(Xcn[s:s + 2000]); c = torch.einsum("vad,jd->vaj", q, Dk)           # [b,3,nk]
        own = torch.tensor(pos[s:s + 2000]); r = torch.arange(len(own))[own >= 0]
        c[r, :, own[own >= 0]] = 0                                                            # drop the test's own direction
        for i, t in enumerate(taus): out[s:s + 2000, :, i] = torch.sinh(c / t).mean(2).numpy()
        ac = c.abs()
        for i, k in enumerate(topk):
            tv, ti = ac.topk(k, dim=2); out[s:s + 2000, :, len(taus) + i] = torch.gather(c, 2, ti).mean(2).numpy()
    return out * M[:, :, None]
KF = {}

ex = pickle.load(open(S + "ocr_txt.pkl", "rb")); Av = A.iloc[SS.starts]
Sm = np.einsum("vad,vbd->vab", Enp, Enp)
sim = np.where(sizes == 2, Sm[:, 0, 1], (Sm[:, 0, 1] + Sm[:, 0, 2] + Sm[:, 1, 2]) / 3)
# an arm that is an exact copy of an earlier arm (the live-thumbnail match goes to the first copy)
later_dup = np.zeros((nv, 3), np.float32); early_dup = np.zeros((nv, 3), np.float32)
for a in range(3):
    for b in range(a):
        d_ = (Sm[:, a, b] > 0.99995) & M[:, a] & M[:, b]; later_dup[d_, a] = 1; early_dup[d_, b] = 1
print("tests with an exact-copy arm: %d; share of later copies that are current: %.3f; of first copies: %.3f" % ((later_dup.sum(1) > 0).sum(), Y[later_dup > 0].mean(), Y[early_dup > 0].mean()))
a1 = np.zeros((nv, 3), np.float32); a1[:, 0] = 1; a2 = np.zeros((nv, 3), np.float32); a2[:, 1] = (sizes == 3)
three = (sizes == 3).astype(np.float32); lag = np.maximum(Av.lag_h.fillna(0).to_numpy(float), 0); views = np.maximum(ex["views"][SS.starts].astype(float), 1)
year = pd.to_datetime(Av.ts, utc=True).dt.year.to_numpy(); tno = Av.test_no.to_numpy()
Z = np.column_stack([three, np.clip(sim, 0.5, 1), np.clip(sim - 0.95, 0, None) * 20, (sim > 0.9999), np.log1p(lag), (lag <= 0.05), (lag > 24), np.log10(views), (tno == 2), (tno >= 3),
                     (year <= 2023), (year == 2025), (year >= 2026), np.log1p(Av.duration_sec.fillna(600).to_numpy(float))]).astype(np.float32)
zn = ["3 arms", "arm similarity", "similarity>.95 (x20)", "exact copy in test", "log lag", "lag<=3min", "lag>24h", "log views", "2nd test", "3rd+ test", "<=2023", "2025", "2026", "log duration"]
Zs = (Z - Z.mean(0)) / Z.std(0)
def habit(kn):
    """channel's leave-own-out tendency to keep arm 1: sum of (arm1 current - expected rate for that test size) over the channel's other known tests, shrunk."""
    p2 = Y[kn & (sizes == 2), 0].mean(); p3 = Y[kn & (sizes == 3), 0].mean(); r = Y[:, 0] - np.where(sizes == 2, p2, p3)
    Sc = np.zeros(nC); Nc = np.zeros(nC); np.add.at(Sc, chi[kn], r[kn]); np.add.at(Nc, chi[kn], 1)
    s = Sc[chi].copy(); n = Nc[chi].copy(); s[kn] -= r[kn]; n[kn] -= 1
    return (s / (n + 5)).astype(np.float32), n
def XP(level):
    def fn(f, kn, ho):
        cols = [later_dup]
        if level >= 1: cols += [a1, a2]
        if level >= 2: cols += [a1 * Zs[:, j][:, None] for j in range(Zs.shape[1])]
        if level >= 3:
            h, n = habit(kn); cols += [a1 * h[:, None] * 10, a1 * (h * np.log1p(n))[:, None] * 3]
        return np.stack(cols, 2) * M[:, :, None]
    return fn
def fit_mix(off, rows, Zm, hab=None, slot=True, mix=True, iters=300):
    o = torch.as_tensor(off[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); z = torch.as_tensor(Zm[rows]); ld = torch.as_tensor(later_dup[rows]); t3 = torch.as_tensor(three[rows])
    P = dict(k=torch.ones(1), g0=torch.tensor([-1.5]), g=torch.zeros(Zm.shape[1]), b=torch.zeros(4), bd=torch.zeros(1), bz=torch.zeros(Zm.shape[1]))
    for p in P.values(): p.requires_grad_(True)
    def prob(o, z, ld, t3, Mt):
        eta = P["k"] * o + P["bd"] * ld
        if slot:
            s1 = P["b"][0] + P["b"][1] * t3 + (z @ P["bz"] if not mix else 0); eta = eta + torch.stack([s1, P["b"][2] * t3, torch.zeros_like(t3)], 1)
        ps = torch.softmax(eta.masked_fill(~Mt, -1e9), 1)
        if not mix: return ps
        pi = torch.sigmoid(P["g0"] + z @ P["g"]); e1 = torch.zeros_like(ps); e1[:, 0] = 1
        return pi[:, None] * e1 + (1 - pi[:, None]) * ps
    opt = torch.optim.LBFGS(list(P.values()), lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); p = prob(o, z, ld, t3, Mt); loss = -(torch.log(p.clamp_min(1e-9)) * Yt).sum() + 0.5 * 1e-2 * sum((q ** 2).sum() for q in P.values()); loss.backward(); return loss
    opt.step(closure)
    def predict(rows2, off2=None):
        with torch.no_grad():
            return prob(torch.as_tensor((off if off2 is None else off2)[rows2]), torch.as_tensor(Zm[rows2]), torch.as_tensor(later_dup[rows2]), torch.as_tensor(three[rows2]), torch.as_tensor(M[rows2])).numpy()
    return predict, {k: v.detach().numpy().copy() for k, v in P.items()}
