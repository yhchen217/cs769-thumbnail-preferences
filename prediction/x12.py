"""Learning curve: how fast does out-of-sample fit improve with the number of training tests? (5 folds; nested random subsets of the known tests.)
Model: one ridge on hand variables + SigLIP + CLIP B/32 vectors; lambda picked per size from a small grid."""
from xcv import *
Xall = pad(np.column_stack([hand_design(), (E - vmean(E)) * np.sqrt(768), (C - vmean(C)) * np.sqrt(512)])); Xh = pad(hand_design())
fracs = (0.0625, 0.125, 0.25, 0.5, 1.0); lams = (1000, 3000, 10000, 30000, 100000); rand = np.log(sizes).mean()
for nm, X, lgrid in (("hand variables only", Xh, (30, 100, 300, 1000)), ("hand + SigLIP + CLIP B/32", Xall, lams)):
    print("\n" + nm)
    for fr in fracs:
        LLs = {l: np.zeros(nv, np.float32) for l in lgrid}; ntr = []
        for f in range(K):
            ho = fold == f; kn = ~ho; u = np.random.default_rng(500 + f).random(nv); sub = kn & (u < fr); ntr.append(sub.sum()); w = None
            for l in sorted(lgrid, reverse=True):
                w = fit_linear(X, sub, l, w0=w); LLs[l][ho] = sc(softmax(X[ho] @ w, M[ho]), ho)["lls"]
        best = min(lgrid, key=lambda l: LLs[l].mean()); g_ = rand - LLs[best].mean(); d = boot_diff(LLs[best], np.full(nv, 0, np.float32) + np.log(sizes).astype(np.float32), chi, B=1000)
        print("  train tests %6d (%.0f%%): best lambda %6g  ll %.4f  gain over random %+.4f [%+.4f,%+.4f]  pseudo-R2 %.2f%%" % (np.mean(ntr), fr * 100, best, LLs[best].mean(), -d[0], -d[2], -d[1], 100 * g_ / rand), flush=True)
