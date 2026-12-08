"""Extra 5-fold numbers for the CS769 final report (2026-12-07).

Same protocol as channel_pred_2026-12-06/xcv.py: 5-fold cross-fitting over all 22,539 tests (fold seed 11),
ridge conditional logit (lambda 3000), ties counted fractionally, channel-cluster bootstrap (B=1000) for paired gains.

Block A  representation ladder: attributes / SigLIP / CLIP B-32, alone and combined; each with
         own-channel memory (SigLIP space, 90-day half-life), per-channel weight shifts (SigLIP space), and both.
Block B  channel information in attribute space: distance from the channel's usual level (leave-one-out norm,
         channels with >= 5 other tests), per-channel shifts on the 62 attributes.

Needs the helper modules and caches of channel_pred_2026-12-06 (xcv.py, mem_lib.py, ovn.py, pred_data.pkl, xcv_cache.pkl);
set PRED_DIR to the folder that holds them.
Writes cs769_pref/results/paper_2026-12-07/extra_5fold.csv
"""
import os, sys, time
PRED_DIR = os.environ.get("PRED_DIR", __import__("os").environ.get("CACHE_DIR", "cache/"))
sys.path.insert(0, PRED_DIR)
from xcv import *  # noqa: F401,F403  (E, C, H, M, Y, g, SS, chi, nC, nv, fold, K, CC, fit_linear, sc, softmax, boot_diff, pad, ...)
src4 = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "prediction", "mem_stage4.py")).read(); exec("def chan_map" + src4.split("def chan_map")[1].split("def run_map")[0])

OUT = "cs769_pref/results/paper_2026-12-07/"; os.makedirs(OUT, exist_ok=True)
t0 = time.time(); rows = []
RAND_LL = float(np.where(M.sum(1) == 2, np.log(2), np.log(3)).mean()); RAND_ACC = float((1 / M.sum(1)).mean())
rows.append(dict(block="reference", model="random", reference="", ll=RAND_LL, acc=RAND_ACC))


def crossfit(Xb, f):
    """ridge score, out-of-fold for the held-out fold and inner-cross-fitted for the known rows"""
    ho = fold == f; kn = ~ho; inner = np.random.default_rng(100 + f).integers(0, 5, nv)
    off = np.zeros((nv, 3), np.float32); w = fit_linear(Xb, kn, 3000); off[ho] = Xb[ho] @ w
    for i in range(5):
        wi = fit_linear(Xb, kn & (inner != i), 3000, w0=w); off[kn & (inner == i)] = Xb[kn & (inner == i)] @ wi
    return off, ho, kn


def record(block, model, reference, LLs, HITs, key, ref_key):
    r = dict(block=block, model=model, reference=reference, ll=float(LLs[key].mean()), acc=float(HITs[key].mean()))
    if ref_key is not None:
        d = boot_diff(LLs[ref_key], LLs[key], chi_ev, B=1000); d2 = boot_diff(HITs[key], HITs[ref_key], chi_ev, B=1000)
        r.update(gain=d[0], lo=d[1], hi=d[2], acc_gain=d2[0], acc_lo=d2[1], acc_hi=d2[2])
    rows.append(r); print("%-10s %-44s ll %.4f acc %.4f %s" % (block, model, r["ll"], r["acc"], ("gain %+.4f [%+.4f,%+.4f] vs %s" % (r["gain"], r["lo"], r["hi"], reference)) if ref_key else ""), flush=True)


# ---------------------------------------------------------------- Block A
Xh = hand_design(); Xv = (E - vmean(E)) * np.sqrt(E.shape[1]); Xc_ = (C - vmean(C)) * np.sqrt(C.shape[1])
XSn = (Xc / np.maximum(np.linalg.norm(Xc, axis=2, keepdims=True), 1e-8)).astype(np.float32)      # within-test centred, unit-norm SigLIP
designs = {"attributes": Xh, "SigLIP": Xv, "CLIP B/32": Xc_, "attributes + SigLIP": np.column_stack([Xh, Xv]),
           "attributes + CLIP B/32": np.column_stack([Xh, Xc_]), "SigLIP + CLIP B/32": np.column_stack([Xv, Xc_])}
LL = {}; HIT = {}
def put(store_key, eta, ho):
    if store_key not in LL:
        LL[store_key] = np.zeros(nv, np.float32); HIT[store_key] = np.zeros(nv, np.float32)
    r = sc(softmax(eta, M[ho]), ho); LL[store_key][ho] = r["lls"]; HIT[store_key][ho] = r["hit"]
for name, X in designs.items():
    Xb = pad(X)
    for f in range(K):
        off, ho, kn = crossfit(Xb, f); own = CC["own"][f]
        f90 = hand_feature(own[0].astype(np.int64), own[1], h=90)[0]; wk, Xf = fit_on_offset([f90], off, kn); off2 = off + Xf @ wk
        put(name, off[ho], ho); put(name + " | + memory", off2[ho], ho)
        W = chan_map(XSn, off, kn, 5); put(name + " | + shifts", off[ho] + np.einsum("bad,bd->ba", XSn[ho], W[chi[ho]]), ho)
        W = chan_map(XSn, off2, kn, 10); put(name + " | + memory + shifts", off2[ho] + np.einsum("bad,bd->ba", XSn[ho], W[chi[ho]]), ho)
    record("A", name, "", LL, HIT, name, None)
    for suf in (" | + memory", " | + shifts", " | + memory + shifts"):
        record("A", name + suf, name, LL, HIT, name + suf, name)
    record("A", name + " | shifts on top of memory", name + " | + memory", LL, HIT, name + " | + memory + shifts", name + " | + memory")
    record("A", name + " | memory on top of shifts", name + " | + shifts", LL, HIT, name + " | + memory + shifts", name + " | + shifts")
    print("   (%.0fs)" % (time.time() - t0), flush=True)
for a, b in (("attributes", "SigLIP"), ("attributes", "CLIP B/32"), ("CLIP B/32", "SigLIP"), ("SigLIP", "attributes + SigLIP"), ("attributes", "attributes + SigLIP"),
             ("CLIP B/32", "attributes + CLIP B/32"), ("SigLIP", "SigLIP + CLIP B/32"), ("CLIP B/32", "SigLIP + CLIP B/32")):
    record("A-compare", b + " vs " + a, a, LL, HIT, b, a)

# ---------------------------------------------------------------- Block B
Xhp = pad(Xh); Hp62 = pad(std_c(H)); Hraw = np.asarray(H, np.float32)
Hpad = np.zeros((nv, 3, Hraw.shape[1]), np.float32); Hpad[g, SS.ji] = Hraw; Hv = Hpad.sum(1) / M.sum(1, keepdims=True)
Cs = np.zeros((nC, Hraw.shape[1])); np.add.at(Cs, chi, Hv); other = np.bincount(chi, minlength=nC)[chi] - 1; has = other >= 5
norm = (Cs[chi] - Hv) / np.maximum(other, 1)[:, None]                       # the channel's usual level, own test left out
Dist = (np.abs(Hraw - norm[g]) * has[g][:, None]).astype(np.float32)        # 0 where the channel has < 5 other tests
Dp = pad(std_c(Dist)); comp = pad(std_c(Dist.mean(1, keepdims=True)))
print("tests with a channel norm %d of %d, channels %d" % (has.sum(), nv, len(np.unique(chi[has]))), flush=True)
LLb = {}; HITb = {}
def putb(k, eta, ho):
    if k not in LLb:
        LLb[k] = np.zeros(nv, np.float32); HITb[k] = np.zeros(nv, np.float32)
    r = sc(softmax(eta, M[ho]), ho); LLb[k][ho] = r["lls"]; HITb[k][ho] = r["hit"]
for f in range(K):
    off, ho, kn = crossfit(Xhp, f); putb("attributes", off[ho], ho)
    wc = fit_linear(comp, kn, 1e-3, offset=off); putb("+ overall distance from channel usual (1 term)", off[ho] + comp[ho] @ wc, ho)
    wd = fit_linear(Dp, kn, 3000, offset=off); off3 = off + Dp @ wd; putb("+ 62 per-attribute distances (ridge 3000)", off3[ho], ho)
    W = chan_map(Hp62, off, kn, 3000); putb("+ per-channel shifts on 62 attributes", off[ho] + np.einsum("bad,bd->ba", Hp62[ho], W[chi[ho]]), ho)
    W = chan_map(Hp62, off3, kn, 3000); putb("+ 62 distances + per-channel shifts", off3[ho] + np.einsum("bad,bd->ba", Hp62[ho], W[chi[ho]]), ho)
record("B", "attributes", "", LLb, HITb, "attributes", None)
for k in list(LLb)[1:]:
    record("B", k, "attributes", LLb, HITb, k, "attributes")

pd.DataFrame(rows).to_csv(OUT + "extra_5fold.csv", index=False); print("saved", OUT + "extra_5fold.csv", "%.0fs" % (time.time() - t0))
