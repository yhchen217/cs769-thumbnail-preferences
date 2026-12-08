"""Shared versus channel-specific effects of each attribute (Figure 2 and Table 4 of the report).

For every attribute, on tests from channels with at least 6 videos (18,795 tests, 686 channels):
  shared terms      continuous x and x^2 / binary x / categorical level dummies
  channel term      continuous |x - m| / binary x * m / categorical (level x m) for every level,
                    m = the channel's usual level, a leave-one-out mean over the channel's other tests
  baseline          the 12 controls and the curiosity-gap / informativeness / CLIP terms of the
                    authors' choice model (built by prepare_infogap / build_unified_cov)
Conditional logit grouped by video, channel-clustered sandwich standard errors.
Output: attribute_tests.csv with coefficients, Wald p-values and log-likelihood gains.

The arm table and the baseline design come from the authors' separate thumbnail project; that code
(_g_cl_infogap_nested_cov_AB.py and its helpers) and the data are not part of this repository.
Set BASELINE_SCRIPTS to the folder that holds it. Run from the data root.
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
os.environ.update(dict(INFOCODE_INFO_RAW="1", INFOCODE_GAP_EXP="1", INFOCODE_KEEP_FLAT="1",
    INFOCODE_INFO_THUMB="infocode/data/mass22k_info_thumb_code21_epqty_go_dur.csv", INFOCODE_INFO_TITLE="infocode/data/mass22k_info_title_v4_epqty_go_dur.csv",
    INFOCODE_GAP_THUMB="infocode/data/mass22k_gap_thumb_v2.csv", INFOCODE_GAP_TITLE="infocode/data/mass22k_gap_title_v3.csv"))
sys.path.insert(0, os.environ.get("BASELINE_SCRIPTS", "mass22k/scripts"))
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.discrete.conditional_models import ConditionalLogit
import _g_cl_infogap_nested_cov_AB as M

MIN_VIDEOS = 6
MIN_LEVEL_SHARE = 0.03
df, designs = M.prepare_infogap()
x_clip, x_sq, x_other, names_other, _ = M.build_unified_cov(designs)
vid = df.video_id.to_numpy(); ch = df.channel_id.to_numpy(); y = df.is_current.to_numpy(int)
keep = df.channel_id.map(df.groupby("channel_id").video_id.nunique()).to_numpy() >= MIN_VIDEOS

# baseline design
core = ["gap_z", "gap_z_sq", "gap_z:title_gap_z", "clarity_z", "clarity_z_sq", "clarity_z:title_clarity_z"]
BASE = {c: df[c].to_numpy(float) for c in core}
BASE["feat_clip"] = x_clip[:, 0]; BASE["feat_clip_sq"] = x_sq[:, 0]
for i, n in enumerate(names_other): BASE[n] = x_other[:, i]
OWN = {"GAP": ["gap_z", "gap_z_sq"], "INFO": ["clarity_z", "clarity_z_sq"], "feat_clip_imgfull_title": ["feat_clip", "feat_clip_sq"]}

vcode = pd.factorize(vid)[0]; ccode = pd.factorize(ch)[0]


def usual(x):
    """Channel usual level: mean over arms within each test, then leave-one-out mean over the channel's other tests."""
    vm = pd.Series(x).groupby(vcode).mean(); vch = pd.Series(ccode).groupby(vcode).first()
    s = vm.groupby(vch).transform("sum"); n = vm.groupby(vch).transform("count")
    return ((s - vm) / (n - 1).clip(lower=1)).to_numpy()[vcode]


def fit(cols):
    X = np.column_stack(cols)[keep]
    r = ConditionalLogit(y[keep], X, groups=vid[keep]).fit(method="bfgs", maxiter=300, disp=0)
    cov, _ = M.cluster_sandwich_cov(X, y[keep], vid[keep], ch[keep], np.asarray(r.params))
    return np.asarray(r.params), cov, float(r.llf)


def wald(b, V, idx):
    d = b[idx]; W = float(d @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ d)
    return float(stats.chi2.sf(W, len(idx)))


def attributes():
    """(name, kind, matrix of attribute columns, baseline terms to drop)."""
    out = []
    for code, d in designs.items():
        a = np.asarray(d[0], float); nm = list(d[1])
        if a.shape[1] > 1:                      # levels used by at least 3% of arms; rarer levels stay in the reference group
            use = [j for j in range(a.shape[1]) if a[keep, j].mean() >= MIN_LEVEL_SHARE]
            out.append((code, "categorical", a[:, use], nm))   # all levels leave the baseline
        elif len(np.unique(a[:, 0])) == 2:
            out.append((code, "binary", (a[:, :1] > a[:, 0].min()).astype(float), [code + "_z"]))
        else:
            x = a[:, 0]; x = (x - x.mean()) / x.std()          # z-scored on the full sample
            out.append((code, "continuous", x[:, None], OWN.get(code, [code + "_z"])))
    for code in ("GAP", "INFO"):
        x = df.gap_z.to_numpy(float) if code == "GAP" else df.clarity_z.to_numpy(float)
        out.append((code, "continuous", x[:, None], OWN[code]))
    return out


if __name__ == "__main__":
    only = sys.argv[1:]; rows = []; t0 = time.time()
    for name, kind, A, drop in attributes():
        if only and name not in only: continue
        bn = [n for n in BASE if n not in drop]; base = [BASE[n] for n in bn]; k = len(bn)
        if kind == "continuous":
            x = A[:, 0]; shared = [x, x * x]; chan = [np.abs(x - usual(x))]
        else:
            shared = [A[:, j] for j in range(A.shape[1])]; chan = [A[:, j] * usual(A[:, j]) for j in range(A.shape[1])]
        _, _, ll0 = fit(base)
        b1, V1, ll1 = fit(base + shared)
        b2, V2, ll2 = fit(base + shared + chan)
        q, c = len(shared), len(chan)
        r = dict(attribute=name, kind=kind, shared_df=q, shared_p=wald(b1, V1, list(range(k, k + q))),
                 channel_df=c, channel_p=wald(b2, V2, list(range(k + q, k + q + c))),
                 gain_shared=ll1 - ll0, gain_channel=ll2 - ll1)
        if kind != "categorical":
            r.update(b=b1[k], b_sq=b1[k + 1] if q == 2 else np.nan, channel_coef=b2[k + q])
        rows.append(r)
        print("%-28s %-11s shared p %.4f  channel p %.4f  gains %.1f / %.1f  (%.0fs)" % (name, kind, r["shared_p"], r["channel_p"], r["gain_shared"], r["gain_channel"], time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(os.environ.get("OUT", "attribute_tests.csv"), index=False)
