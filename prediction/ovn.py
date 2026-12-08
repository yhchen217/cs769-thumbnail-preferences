"""Shared setup for the overnight runs: data, random hold-out split, scoring, result log."""
import sys, os, json, pickle, time
import numpy as np, pandas as pd, torch

S = __import__("os").environ.get("CACHE_DIR", "cache/")
OUT = "mass22k/channel_pred_2026-12-06/"
os.makedirs(OUT, exist_ok=True); os.makedirs(S + "ovn_ll", exist_ok=True)
sys.path.insert(0, S)
from predlib import Sets, softmax, fit_cl, scores, boot_diff  # noqa

_P = pickle.load(open(S + "pred_data.pkl", "rb"))
A = _P["A"]; H = np.asarray(_P["H"], float); hn = list(_P["hn"])
E = np.asarray(_P["E"], np.float32); T = np.asarray(_P["T"], np.float32); C = np.asarray(_P["C"], np.float32)
vid = A.video_id.to_numpy(); SS = Sets(vid); g = SS.gi; nv = len(SS.starts); na = len(vid)
y = A.is_current.to_numpy(float); Y = SS.pad(y); M = SS.mask
vch = A.channel_id.to_numpy()[SS.starts]; chi = pd.factorize(vch)[0]; nC = chi.max() + 1
tsi = pd.to_datetime(A.ts, utc=True).astype("int64").to_numpy()[SS.starts]; tday = tsi / 86400e9
sizes = SS.sizes

# ---- random hold-out: same 30% as the hierarchical runs (seed 0); 15% of all videos as validation
SEED = int(os.environ.get("OVN_SEED", "0"))      # 0 = the main split; other values = replication splits
te = np.random.default_rng(SEED).random(nv) < 0.30
va = (~te) & (np.random.default_rng(100 + SEED).random(nv) < 0.2143)
tr = ~te & ~va
fit = ~te
arm_tr, arm_va, arm_te, arm_fit = tr[g], va[g], te[g], fit[g]
cl_te = pd.factorize(vch[te])[0]; cl_va = pd.factorize(vch[va])[0]


def vmean(X):
    return (np.add.reduceat(X, SS.starts, axis=0) / sizes[:, None])[g]


def std_c(X, rows=None):
    """within-test centred, scaled by the SD of the centred values on fit (non-test) arms"""
    rows = arm_fit if rows is None else rows
    Xc = X - vmean(X); sd = Xc[rows].std(0); sd[sd < 1e-9] = 1
    return (Xc / sd).astype(np.float32)


CONT = [j for j in range(H.shape[1]) if len(np.unique(H[:, j])) > 2]


def hand_design():
    return np.column_stack([std_c(H), std_c(H[:, CONT] ** 2)])


def sc(p, rows):
    """log loss and top-1 accuracy; tied top probabilities count fractionally (no first-arm advantage)"""
    Yr = Y[rows]; Mr = M[rows]; pm = np.where(Mr, p, -1.0); mx = pm.max(1, keepdims=True)
    tie = (pm >= mx - 1e-6) & Mr; hit = (Yr * tie).sum(1) / tie.sum(1)
    lls = -np.log(np.clip((p * Yr).sum(1), 1e-12, 1.0))
    return {"acc": float(hit.mean()), "ll": float(lls.mean()), "hit": hit, "lls": lls}


RAND_LL_TE = float(np.log(sizes[te]).mean()); RAND_LL_VA = float(np.log(sizes[va]).mean())
RAND_ACC_TE = float((1 / sizes[te]).mean())


def log_result(name, family, p_va, p_te, note="", extra=None):
    """p_va / p_te: probabilities [n_val,3] / [n_test,3] (either may be None)"""
    if SEED:
        name = name + "@s%d" % SEED
    rec = {"name": name, "family": family, "note": note, "time": time.strftime("%H:%M:%S"), "split_seed": SEED}
    if p_va is not None:
        r = sc(p_va, va); rec["val_acc"] = r["acc"]; rec["val_ll"] = r["ll"]
        np.save(S + "ovn_ll/%s__va.npy" % name, np.column_stack([r["lls"], r["hit"]]).astype(np.float32))
    if p_te is not None:
        r = sc(p_te, te); rec["test_acc"] = r["acc"]; rec["test_ll"] = r["ll"]
        np.save(S + "ovn_ll/%s__te.npy" % name, np.column_stack([r["lls"], r["hit"]]).astype(np.float32))
    if extra:
        rec.update(extra)
    with open(OUT + "results.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("  [%s] %-46s val %.4f/%.4f  test %.4f/%.4f  %s" % (family, name, rec.get("val_acc", np.nan), rec.get("val_ll", np.nan),
                                                              rec.get("test_acc", np.nan), rec.get("test_ll", np.nan), note), flush=True)
    return rec


def paired(name_a, name_b, which="te", B=2000):
    """a minus b: positive log-loss gain means a is better. returns (ll gain, lo, hi, acc gain, lo, hi)"""
    if SEED:
        name_a, name_b = name_a + "@s%d" % SEED, name_b + "@s%d" % SEED
    a = np.load(S + "ovn_ll/%s__%s.npy" % (name_a, which)); b = np.load(S + "ovn_ll/%s__%s.npy" % (name_b, which))
    cl = cl_te if which == "te" else cl_va
    d, lo, hi = boot_diff(b[:, 0], a[:, 0], cl, B=B); d2, lo2, hi2 = boot_diff(a[:, 1], b[:, 1], cl, B=B)
    return d, lo, hi, d2, lo2, hi2


# ---- generic listwise linear model in torch (L2 penalty, full-batch L-BFGS)
def fit_linear(Xp, rows, lam, w0=None, offset=None, iters=200):
    X = torch.as_tensor(Xp[rows], dtype=torch.float32); Yt = torch.as_tensor(Y[rows], dtype=torch.float32)
    Mt = torch.as_tensor(M[rows]); off = None if offset is None else torch.as_tensor(offset[rows], dtype=torch.float32)
    w = torch.zeros(X.shape[2]) if w0 is None else torch.as_tensor(w0, dtype=torch.float32).clone()
    w.requires_grad_(True); opt = torch.optim.LBFGS([w], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); eta = X @ w
        if off is not None:
            eta = eta + off
        loss = -(torch.log_softmax(eta.masked_fill(~Mt, -1e9), 1) * Yt).sum() + 0.5 * lam * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return w.detach().numpy()


def ridge_path(Xp, lams=(30, 100, 300, 1000, 3000, 10000, 30000), offset=None):
    """tune lam on validation (fit on train), then refit on train+val. returns (p_va, p_te, lam, w)"""
    best = None; w = None
    for lam in sorted(lams, reverse=True):
        w = fit_linear(Xp, tr, lam, w0=w, offset=offset)
        eta = Xp[va] @ w + (0 if offset is None else offset[va]); l = sc(softmax(eta, M[va]), va)["ll"]
        if best is None or l < best[0]:
            best = (l, lam, w.copy(), softmax(eta, M[va]))
    wf = fit_linear(Xp, fit, best[1], w0=best[2], offset=offset)
    eta = Xp[te] @ wf + (0 if offset is None else offset[te])
    return best[3], softmax(eta, M[te]), best[1], wf
