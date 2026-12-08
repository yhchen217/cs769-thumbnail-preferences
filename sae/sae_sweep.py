"""Train SAE variants on thumbnail embeddings and test the features as predictors (random hold-out)."""
import sys, os, time, pickle
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np, torch, scipy.sparse as sp
from ovn import *
from sae_lib import train_sae, prep, l1_path

torch.set_num_threads(int(os.environ.get("NT", "4")))
os.makedirs(S + "sae", exist_ok=True)
Xh = hand_design()


def pad32(X):
    Xp = np.zeros((nv, M.shape[1], X.shape[1]), np.float32); Xp[g, SS.ji] = X
    return Xp


def chan_center(X):
    ca = chi[g]; s = np.zeros((nC, X.shape[1]), np.float64); np.add.at(s, ca, X); c = np.bincount(ca, minlength=nC)[:, None]
    return (X - (s / c)[ca]).astype(np.float32)


def get_input(src, kind):
    X = {"siglip": E, "clip": C}[src]
    if kind == "raw":
        return X
    if kind == "diff":
        return (X - vmean(X)).astype(np.float32)
    if kind == "chan":
        return chan_center(X)
    raise ValueError(kind)


def evaluate(name, Z, family="sae", stats=None):
    """Z [n_arms, m] nonnegative activations (or any dense features)"""
    Zc = Z - vmean(Z)
    varies = (np.add.reduceat((np.abs(Zc) > 1e-8).astype(np.int32), SS.starts, axis=0) > 0)[fit].sum(0)
    keep = np.where(varies >= 30)[0]
    Zs = std_c(Z[:, keep]); Zp = pad32(Zs); note = "m=%d used=%d" % (Z.shape[1], len(keep))
    if stats:
        note += " fvu=%.3f L0=%.1f dead=%.2f" % (stats["fvu_hold"], stats["L0"], stats["dead"])
    pv, pt, lam, w = ridge_path(Zp, lams=(100, 300, 1000, 3000, 10000, 30000, 100000)); log_result(name + "|all", family, pv, pt, note + " lam=%g" % lam)
    Hp = pad32(Xh)
    pv, pt, lam, w = ridge_path(np.concatenate([Hp, Zp], 2), lams=(300, 1000, 3000, 10000, 30000, 100000)); log_result(name + "|hand+all", family, pv, pt, "lam=%g" % lam)
    # sparse selection on the training part only
    Xt = torch.as_tensor(Zp[tr]); lams, W = l1_path(Xt, torch.as_tensor(Y[tr], dtype=torch.float32), torch.as_tensor(M[tr]), n_lam=30)
    W = W.numpy(); nz = (W != 0).sum(1)
    vll = [sc(softmax(Zp[va] @ W[i], M[va]), va)["ll"] for i in range(len(lams))]
    ib = int(np.argmin(vll)); sel = {}
    sel["best"] = np.where(W[ib] != 0)[0]
    for target in (10, 20, 50):
        i = int(np.argmin(np.abs(nz - target))); sel["n%d" % target] = np.where(W[i] != 0)[0]
    out = {"keep": keep, "lams": lams, "nz": nz, "val_ll": vll, "sel": {k: keep[v] for k, v in sel.items()}, "coef_best": W[ib]}
    for k, idx in sel.items():
        if len(idx) == 0:
            continue
        Xs = Zp[:, :, idx]
        pv, pt, lam, w = ridge_path(Xs, lams=(10, 100, 1000, 10000, 100000)); log_result(name + "|sel_%s" % k, family, pv, pt, "n=%d lam=%g" % (len(idx), lam))
        pv, pt, lam, w = ridge_path(np.concatenate([Hp, Xs], 2), lams=(300, 1000, 3000, 10000, 30000)); log_result(name + "|hand+sel_%s" % k, family, pv, pt, "n=%d lam=%g" % (len(idx), lam))
        out["w_hand+sel_%s" % k] = w
    pickle.dump(out, open(S + "sae/%s_sel.pkl" % name, "wb"))


if __name__ == "__main__":
    cfgs = [c.split(":") for c in sys.argv[1].split(",")]
    for cfg in cfgs:
        t0 = time.time()
        if cfg[0] in ("pca", "ica"):
            src, m = cfg[1], int(cfg[2]); X, mu, s_ = prep(get_input(src, "raw"))
            from sklearn.decomposition import PCA, FastICA
            Z = (PCA(m, random_state=0) if cfg[0] == "pca" else FastICA(m, random_state=0, max_iter=400, whiten="unit-variance")).fit_transform(X).astype(np.float32)
            name = "%s_%s_m%d" % (cfg[0], src, m); np.save(S + "sae/%s_Z.npy" % name, Z); evaluate(name, Z, family="decomp")
            if cfg[0] == "ica":   # signed components -> also split into positive / negative parts (sparse-ish, one-sided like SAE features)
                Z2 = np.concatenate([np.maximum(Z, 0), np.maximum(-Z, 0)], 1); evaluate(name + "_split", Z2, family="decomp")
        else:
            src, kind, m, k = cfg[0], cfg[1], int(cfg[2]), cfg[3]; seed = int(cfg[4]) if len(cfg) > 4 else 0
            X, mu, s_ = prep(get_input(src, kind))
            if k.startswith("l1"):
                sae, Z, st = train_sae(X, m, k=None, l1=float(k[2:]), seed=seed)
            else:
                sae, Z, st = train_sae(X, m, k=int(k), seed=seed)
            name = "sae_%s_%s_m%d_k%s_s%d" % (src, kind, m, k, seed)
            sp.save_npz(S + "sae/%s_Z.npz" % name, sp.csr_matrix(Z)); torch.save({"state": sae.state_dict(), "mu": mu, "scale": s_, "stats": st}, S + "sae/%s_model.pt" % name)
            evaluate(name, Z, stats=st)
        print("   done %s in %.0fs" % (":".join(cfg), time.time() - t0), flush=True)
    print("DONE")
