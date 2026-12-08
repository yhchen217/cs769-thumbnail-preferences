"""Clean final ladder (content only; no slot position, no set-structure features, which pick up the exact-copy artefact):
baseline -> more encoders -> channel memory -> channel typicality -> per-channel shifts. 5 folds; plus accuracy by model confidence."""
from xfeat import *
EXTRA = [n for n in os.environ.get("EXTRA", "").split(",") if n]; XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)
ENC = [("CLIP B/32", pad((C - vmean(C)) * np.sqrt(C.shape[1])))]
for n in EXTRA:
    V_ = np.load(S + n + ".npy").astype(np.float32); V_ = V_ / np.maximum(np.linalg.norm(V_, axis=1, keepdims=True), 1e-9); ENC.append((n, pad((V_ - vmean(V_)) * np.sqrt(V_.shape[1]))))
def group_map(Xp, off, rows, lam, grp, nG, iters=60):
    X = torch.as_tensor(Xp[rows]); Yt = torch.as_tensor(Y[rows], dtype=torch.float32); Mt = torch.as_tensor(M[rows]); o = torch.as_tensor(off[rows]); c = torch.as_tensor(grp[rows])
    W = torch.zeros(nG, Xp.shape[2], requires_grad=True); opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); eta = o + torch.einsum("bad,bd->ba", X, W[c]); loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure); return W.detach().numpy()
LL = {}; HIT = {}; PM = {}; order_ = []
def put(name, eta, ho):
    if name not in LL: LL[name] = np.zeros(nv, np.float32); HIT[name] = np.zeros(nv, np.float32); PM[name] = np.zeros(nv, np.float32); order_.append(name)
    p = softmax(eta, M[ho]); r = sc(p, ho); LL[name][ho] = r["lls"]; HIT[name][ho] = r["hit"]; PM[name][ho] = np.where(M[ho], p, 0).max(1)
t0 = time.time()
for f in range(K):
    ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv); off0 = CC["off_base"][f]; put("base (hand + SigLIP)", off0[ho], ho); put("previous: base + memory", CC["off_mem"][f][ho], ho)
    W = group_map(XSn, CC["off_mem"][f], kn, 10, chi.astype(np.int64), nC); put("previous best: base + memory + channel shifts", (CC["off_mem"][f] + np.einsum("bad,bd->ba", XSn, W[chi]))[ho], ho)
    offA = off0.copy()
    for nm, Xenc in ENC:
        new = offA.copy(); w = fit_linear(Xenc, kn, 3000, offset=offA); new[ho] = offA[ho] + Xenc[ho] @ w
        for i in range(5):
            wi = fit_linear(Xenc, kn & (inner != i), 3000, offset=offA, w0=w); r_ = kn & (inner == i); new[r_] = offA[r_] + Xenc[r_] @ wi
        offA = new; put("+ " + nm, offA[ho], ho)
    own = CC["own"][f]; mem = hand_feature(own[0], own[1], h=90)[0]; mem = mem[:, :, None] if mem.ndim == 2 else mem; T4 = typ(f, kn, ho)
    def few(cols, off):
        X = np.concatenate(cols, 2).astype(np.float32); sd = X[kn][M[kn]].std(0); sd[sd < 1e-9] = 1; X = X / sd; w = fit_linear(X, kn, 1e-3, offset=off); return (off + X @ w).astype(np.float32)
    o1 = few([mem], offA); put("+ channel memory", o1[ho], ho); o2 = few([mem, T4[:, :, [0, 2]]], offA); put("+ channel typicality", o2[ho], ho)
    W = group_map(XSn, o2, kn, 10, chi.astype(np.int64), nC); o3 = (o2 + np.einsum("bad,bd->ba", XSn, W[chi])).astype(np.float32); put("+ per-channel shifts", o3[ho], ho)
    print("fold %d %.0fs" % (f, time.time() - t0), flush=True)
rand = np.log(sizes[EV]).mean(); print("\n%d tests | random ll %.4f acc %.4f" % (EV.sum(), rand, (1 / sizes[EV]).mean())); prev = None
for n in order_:
    s = "%-48s ll %.4f acc %.4f R2 %.2f%%" % (n, LL[n][EV].mean(), HIT[n][EV].mean(), 100 * (1 - LL[n][EV].mean() / rand))
    refs = [] if prev is None or n.startswith("previous") else [prev]
    if n == "+ per-channel shifts": refs.append("previous best: base + memory + channel shifts")
    if n == "+ channel memory": refs.append("previous: base + memory")
    for r in refs:
        d = boot_diff(LL[r][EV], LL[n][EV], chi_ev, B=2000); d2 = boot_diff(HIT[n][EV], HIT[r][EV], chi_ev, B=2000); s += " | vs [%s] %+.4f [%+.4f,%+.4f] acc %+.4f [%+.4f,%+.4f]" % (r[:28], *d, *d2)
    print(s, flush=True)
    if not n.startswith("previous"): prev = n
fin = "+ per-channel shifts"; print("\naccuracy by confidence of the final model (2-arm tests; chance 50%)")
two = EV & (sizes == 2); q = pd.qcut(PM[fin][two], 5, labels=False, duplicates="drop")
for b in range(int(q.max()) + 1):
    mk = q == b; print("  confidence quintile %d: predicted prob. of favourite %.3f | accuracy %.3f | n %d" % (b + 1, PM[fin][two][mk].mean(), HIT[fin][two][mk].mean(), mk.sum()))
top = PM[fin][two] >= np.quantile(PM[fin][two], 0.95); print("  top 5%%: predicted %.3f | accuracy %.3f | n %d" % (PM[fin][two][top].mean(), HIT[fin][two][top].mean(), top.sum()))
pickle.dump(dict(LL=LL, HIT=HIT, PM=PM), open(S + "x15_results_s%d_%s.pkl" % (FS, "_".join(EXTRA)), "wb"))
