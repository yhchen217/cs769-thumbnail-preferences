#!/usr/bin/env python3
"""Model 2: nonlinear models on the same interpretable attributes.

Three learners, all fed the arm attributes x (same design matrix as model 1)
and the content vector t_v:

  XGBoost  rank:pairwise with group = video, so it only compares arms of the
           same video (the tree analogue of the conditional logit). Gives one
           score per arm.
  Random forest, SVM (RBF kernel via Nystroem + linear SVM)
           These have no grouped objective, so they are trained on pairs:
           features [x_a - x_b, t_v], label 1 if a is the current arm. Both
           orders of every (winner, loser) pair are used. The score of arm j is
           sum_k g(j, k) with g antisymmetrised, g(j,k) = (f(j,k) - f(k,j)) / 2.

Scores become probabilities with a within-video softmax whose temperature is
fit on validation. Hyperparameters are picked on validation log-loss, the
model is refit on train+val, and reported once on test, for both splits.

Variants: "global" = x only; "global+content" = x + t_v. XGBoost also gets
"global+channel+content", which adds the channel as a categorical feature
(channels with < 5 training videos share one level), the tree version of a
channel layer. RF and SVM have no channel layer.

Interpretation (held-out-video split, refit model, test videos):
  m2_perm_importance.csv  rise in test log-loss when one attribute (all its
                          dummy columns together) or the whole t_v block is
                          shuffled across arms; mean of 3 shuffles. All three learners.
  m2_shap_xgb.csv         XGBoost SHAP, centred within video, mean |value|
  m2_shap_rf.csv          RF SHAP on pair features, mean |value|

Outputs: m2_trees_metrics.csv, m2_trees_tuning.csv and the files above.

Round 2: CS769_FEATS=relative replaces x by x̃ = x - z̄_c, z̄_c = mean of x over
the channel's arms in the fitting set (train while tuning, train+val when
refitting; unseen channels -> 0; on split_channel the channel's own arms).
Variants "global" and "global+content" only, no interpretation step; outputs
go to results/r2/m2_trees_{metrics,tuning}_relative.csv. For RF and SVM the
pair features x_a - x_b do not change (z̄_c is shared by the arms of a video),
so their relative rows should match the absolute ones up to float rounding.
CS769_FEATS=profile keeps x and appends z̄_c (same profile) as extra columns,
"[x, z̄_c]"; this is the main round-2 model-2 row (run with CS769_LEARNERS=xgb),
relative is an appendix. Outputs results/r2/m2_trees_*_profile.csv.

Round 3: CS769_FEATS=profile_topic appends, on top of [x, z̄_c], the channel
topic profile s_c (mean SBERT title+description PCs over the channel's videos,
common.channel_topic_profile; fitting videos on split_video, unseen -> 0; the
channel's own videos on split_channel): "[x, z̄_c, s_c]". Outputs
results/r3/m2_trees_*_profile_topic.csv.

On a Mac without Homebrew libomp, xgboost cannot load; borrow sklearn's copy and
keep the default fallback dirs (llvmlite, needed by shap, loads from /usr/lib):
  DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.9/site-packages/sklearn/.dylibs:/usr/local/lib:/usr/lib \
  .venv/bin/python cs769_pref/scripts/06_model_trees.py
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from common import (SPLITS, RESULTS, SEED, channel_profile, channel_topic_profile, choice_metrics, design_matrix, fit_temperature,
                    group_index, load_arms, load_splits, load_text_features, text_feature_names)

N_JOBS = int(os.environ.get("CS769_N_JOBS", os.cpu_count() or 1))
MIN_CH_VIDEOS = 5
MAX_CODES = 5000  # fixed category set so train and test share one encoding
FEATS = os.environ.get("CS769_FEATS", "absolute")
assert FEATS in ("absolute", "relative", "profile", "profile_topic"), FEATS
OUT, SUF = (RESULTS / ("r3" if FEATS == "profile_topic" else "r2"), f"_{FEATS}") if FEATS != "absolute" \
    else (RESULTS, "")
SUF += os.environ.get("CS769_OUT_TAG", "")  # e.g. _chsplit, so a second split run keeps the first
OUT.mkdir(parents=True, exist_ok=True)

XGB_N_GRID = [25, 50, 100, 200, 400, 700, 1000, 1500, 2000]  # tree counts scored on validation
XGB_GRID = [dict(max_depth=d, min_child_weight=m) for d in (3, 6) for m in (1, 10)]
RF_GRID = [dict(min_samples_leaf=l, max_features=f) for l in (5, 20) for f in ("sqrt", 0.3)]
SVM_GRID = [dict(gamma_mult=g, C=c) for g in (0.5, 2.0) for c in (0.1, 1.0)]


# ---------------------------------------------------------------- features
def arm_features(Xa, Tv, vids, variant, ch_codes=None):
    """Arm-level feature matrix for a variant (t_v repeated over arms)."""
    starts, sizes = group_index(vids)
    parts = [Xa]
    if "content" in variant:
        parts.append(np.repeat(Tv, sizes, axis=0))
    F = np.hstack(parts).astype(np.float32)
    if "channel" in variant:
        F = pd.DataFrame(F)
        F.columns = [f"f{i}" for i in range(F.shape[1])]
        F["channel"] = pd.Categorical(np.repeat(ch_codes, sizes), categories=np.arange(MAX_CODES))
    return F


def pairs_all(vids):
    """All ordered pairs (j, k), j != k, within each video; arm row indices."""
    starts, sizes = group_index(vids)
    J, K, G = [], [], []
    for g, (a, n) in enumerate(zip(starts, sizes)):
        for j in range(n):
            for k in range(n):
                if j != k:
                    J.append(a + j)
                    K.append(a + k)
                    G.append(g)
    return np.array(J), np.array(K), np.array(G)


def pair_matrix(Xa, Tv, J, K, G, variant):
    D = Xa[J] - Xa[K]
    if "content" in variant:
        D = np.hstack([D, Tv[G]])
    return D.astype(np.float32)


def pair_scores(fvals, J, K, n_arms):
    """Antisymmetrise ordered-pair outputs and sum to arm scores."""
    key = {(j, k): i for i, (j, k) in enumerate(zip(J, K))}
    g = np.array([(fvals[i] - fvals[key[(k, j)]]) / 2 for i, (j, k) in enumerate(zip(J, K))])
    s = np.zeros(n_arms)
    np.add.at(s, J, g)
    return s


# ---------------------------------------------------------------- learners
class XGB:
    name = "XGBoost (rank:pairwise)"

    def __init__(self, max_depth, min_child_weight, n_estimators=2000):
        self.kw = dict(max_depth=max_depth, min_child_weight=min_child_weight)
        self.n_estimators = n_estimators

    def fit(self, Xa, Tv, vids, y, ch_codes, variant, eval_data=None):
        import xgboost as xgb

        F = arm_features(Xa, Tv, vids, variant, ch_codes)
        qid = np.repeat(np.arange(len(group_index(vids)[0])), group_index(vids)[1])
        kw = dict(objective="rank:pairwise", learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", n_jobs=N_JOBS, random_state=SEED,
                  enable_categorical=True, max_cat_to_onehot=1, **self.kw)
        if eval_data is not None:
            Xe, Te, ve, ye, ce = eval_data
            Fe = arm_features(Xe, Te, ve, variant, ce)
            qe = np.repeat(np.arange(len(group_index(ve)[0])), group_index(ve)[1])
            # NDCG early stopping stops at tree 1 on 2-3 arm sets, so pick the
            # number of trees by validation log-loss (after temperature) instead.
            self.m = xgb.XGBRanker(n_estimators=self.n_estimators, **kw)
            self.m.fit(F, y, qid=qid, verbose=False)
            best = None
            for n in XGB_N_GRID:
                s = self.m.predict(Fe, iteration_range=(0, n))
                ll = choice_metrics(fit_temperature(s, ye, ve) * s, ye, ve)["log_loss"]
                if best is None or ll < best[0]:
                    best = (ll, n)
            self.best_n = best[1]
            self._iter = (0, self.best_n)
        else:
            self.m = xgb.XGBRanker(n_estimators=self.n_estimators, **kw)
            self.m.fit(F, y, qid=qid, verbose=False)
            self.best_n = self.n_estimators
        return self

    def score(self, Xa, Tv, vids, variant, ch_codes=None):
        return self.m.predict(arm_features(Xa, Tv, vids, variant, ch_codes),
                              iteration_range=getattr(self, "_iter", (0, 0)))


class PairLearner:
    def fit(self, Xa, Tv, vids, y, ch_codes, variant, eval_data=None):
        starts, sizes = group_index(vids)
        J, K, G, lab = [], [], [], []
        for g, (a, n) in enumerate(zip(starts, sizes)):
            w = a + int(np.argmax(y[a:a + n]))
            for k in range(a, a + n):
                if k != w:  # both orders of every (winner, loser) pair
                    J += [w, k]
                    K += [k, w]
                    G += [g, g]
                    lab += [1, 0]
        J, K, G = map(np.array, (J, K, G))
        self._fit(pair_matrix(Xa, Tv, J, K, G, variant), np.array(lab))
        return self

    def score(self, Xa, Tv, vids, variant, ch_codes=None):
        J, K, G = pairs_all(vids)
        f = self._f(pair_matrix(Xa, Tv, J, K, G, variant))
        return pair_scores(f, J, K, len(vids))


class RF(PairLearner):
    name = "Random forest (pairs)"

    def __init__(self, min_samples_leaf, max_features, n_estimators=300):
        self.m = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                        max_features=max_features, n_jobs=N_JOBS, random_state=SEED)

    def _fit(self, D, lab):
        self.m.fit(D, lab)

    def _f(self, D):
        p = np.clip(self.m.predict_proba(D)[:, 1], 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))


class SVM(PairLearner):
    name = "SVM (RBF, pairs)"

    def __init__(self, gamma_mult, C):
        self.gamma_mult, self.C = gamma_mult, C

    def _fit(self, D, lab):
        gamma = self.gamma_mult / D.shape[1]
        self.m = make_pipeline(Nystroem(gamma=gamma, n_components=1000, random_state=SEED),
                               LinearSVC(C=self.C, dual=False, max_iter=5000))
        self.m.fit(D, lab)

    def _f(self, D):
        return self.m.decision_function(D)


LEARNERS = {
    "xgb": (XGB, XGB_GRID, ["global", "global+content", "global+channel+content"]),
    "rf": (RF, RF_GRID, ["global", "global+content"]),
    "svm": (SVM, SVM_GRID, ["global", "global+content"]),
}


# ---------------------------------------------------------------- data
def arm_rows(vids_all, keep_videos):
    return np.flatnonzero(np.isin(vids_all, keep_videos))


def channel_codes(ch_video, fit_mask):
    """Integer codes; channels with < MIN_CH_VIDEOS fitting videos (or unseen) -> 0."""
    cnt = pd.Series(ch_video[fit_mask]).value_counts()
    keep = cnt[cnt >= MIN_CH_VIDEOS].index
    pos = {c: i + 1 for i, c in enumerate(keep)}
    return np.array([pos.get(c, 0) for c in ch_video])


def main():
    arms = load_arms()
    X, meta = design_matrix(arms)
    Xa = X.to_numpy().astype(np.float32)
    vids = arms["video_id"].to_numpy()
    y = arms["is_current"].to_numpy()
    starts, sizes = group_index(vids)
    video_order = vids[starts]
    ch_video = arms["channel_id"].to_numpy()[starts]
    Tv = load_text_features(video_order)
    sp = load_splits().set_index("video_id").loc[video_order]
    which = os.environ.get("CS769_LEARNERS", "xgb,rf,svm").split(",")
    arm_ch = arms["channel_id"].to_numpy()

    def features_for(split, lab, fit_labels):
        """x, x - z̄_c, or [x, z̄_c], with the profile taken from the fitting arms."""
        if FEATS == "absolute":
            return Xa
        arm_lab = np.repeat(lab, sizes)
        arm_fit = np.ones(len(Xa), bool) if split == "split_channel" else np.isin(arm_lab, fit_labels)
        prof = channel_profile(Xa, arm_ch, arm_fit, arm_ch)
        if FEATS == "profile":
            return np.hstack([Xa, prof]).astype(np.float32)
        if FEATS == "profile_topic":
            vid_fit = np.ones(len(lab), bool) if split == "split_channel" else np.isin(lab, fit_labels)
            topic = channel_topic_profile(video_order, ch_video, vid_fit)
            return np.hstack([Xa, prof, np.repeat(topic, sizes, axis=0)]).astype(np.float32)
        return (Xa - prof).astype(np.float32)

    rows, tuning, keep_models = [], [], {}
    for split in SPLITS:
        lab = sp[split].to_numpy()

        def subset(vmask, codes, Xuse):
            r = arm_rows(vids, video_order[vmask])
            return Xuse[r], Tv[vmask], vids[r], y[r], codes[vmask]

        X_tr = features_for(split, lab, ["train"])
        X_trv = features_for(split, lab, ["train", "val"])

        for key in which:
            cls, grid, variants = LEARNERS[key]
            for variant in variants:
                if FEATS != "absolute" and "channel" in variant:
                    continue
                codes = channel_codes(ch_video, lab == "train")
                tr, va = subset(lab == "train", codes, X_tr), subset(lab == "val", codes, X_tr)
                best = None
                for hp in grid:
                    t0 = time.time()
                    m = cls(**hp).fit(*tr, variant, eval_data=va if key == "xgb" else None)
                    s = m.score(va[0], va[1], va[2], variant, va[4])
                    temp = fit_temperature(s, va[3], va[2])
                    r = choice_metrics(temp * s, va[3], va[2])
                    extra = dict(n_estimators=m.best_n) if key == "xgb" else {}
                    tuning.append(dict(split=split, learner=key, variant=variant, **hp, **extra, feats=FEATS,
                                       temperature=temp, val_log_loss=r["log_loss"], val_accuracy=r["accuracy"],
                                       seconds=time.time() - t0))
                    print(f"  [{split}] {key} {variant:22s} {hp} {extra} val ll={r['log_loss']:.4f} "
                          f"acc={r['accuracy']:.4f} ({time.time() - t0:.0f}s)", flush=True)
                    if best is None or r["log_loss"] < best[0]:
                        best = (r["log_loss"], hp, extra, temp)
                _, hp, extra, temp = best
                trv = np.isin(lab, ["train", "val"])
                codes = channel_codes(ch_video, trv)
                tv, te = subset(trv, codes, X_trv), subset(lab == "test", codes, X_trv)
                kw = dict(hp)
                if key == "xgb":
                    kw["n_estimators"] = extra["n_estimators"]
                m = cls(**kw).fit(*tv, variant)
                s = m.score(te[0], te[1], te[2], variant, te[4])
                r = choice_metrics(temp * s, te[3], te[2])
                r.update(model=f"M2 {cls.name}", split=split, variant=variant, feats=FEATS,
                         hyperparams=str({**hp, **extra}), temperature=temp)
                rows.append(r)
                print(f"[{split}] TEST {key} {variant:22s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f}",
                      flush=True)
                if split == "split_video" and variant == "global+content":
                    keep_models[key] = (m, temp, te)
                pd.DataFrame(rows).to_csv(OUT / f"m2_trees_metrics{SUF}.csv", index=False)
                pd.DataFrame(tuning).to_csv(OUT / f"m2_trees_tuning{SUF}.csv", index=False)

    if FEATS == "absolute":
        interpret(keep_models, X, meta)
    print("done")


# ---------------------------------------------------------------- interpretation
def attribute_groups(X, meta):
    groups = {}
    for i, c in enumerate(X.columns):
        groups.setdefault(meta[c]["source"], []).append(i)
    return groups


def interpret(keep_models, X, meta):
    rng = np.random.default_rng(SEED)
    groups = attribute_groups(X, meta)
    disp = {meta[c]["source"]: meta[c]["display"].split(" = ")[0] for c in X.columns}
    dim = {meta[c]["source"]: meta[c]["dim"] for c in X.columns}
    rows = []
    for key, (m, temp, te) in keep_models.items():
        Xe, Te, ve, ye, ce = te
        base = choice_metrics(temp * m.score(Xe, Te, ve, "global+content"), ye, ve)["log_loss"]
        blocks = list(groups.items()) + [("content t_v", None)]
        for src, cols in blocks:
            rises = []
            for _ in range(3):
                Xp, Tp = Xe.copy(), Te.copy()
                if cols is None:
                    Tp = Tp[rng.permutation(len(Tp))]
                else:
                    perm = rng.permutation(len(Xp))
                    Xp[:, cols] = Xp[perm][:, cols]
                ll = choice_metrics(temp * m.score(Xp, Tp, ve, "global+content"), ye, ve)["log_loss"]
                rises.append(ll - base)
            rows.append(dict(learner=key, attribute_source=src, attribute=disp.get(src, src),
                             group=dim.get(src, "Content"), loss_rise=float(np.mean(rises)),
                             loss_rise_sd=float(np.std(rises))))
            print(f"  perm {key} {src:28s} {np.mean(rises):+.4f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "m2_perm_importance.csv", index=False)

    try:
        import shap
    except ImportError:
        print("shap not installed; skipping SHAP")
        return
    names = list(X.columns) + text_feature_names()
    if "xgb" in keep_models:
        m, temp, (Xe, Te, ve, ye, ce) = keep_models["xgb"]
        F = arm_features(Xe, Te, ve, "global+content")
        phi = shap.TreeExplainer(m.m.get_booster()).shap_values(F)
        dfp = pd.DataFrame(phi, columns=names)
        cen = dfp - dfp.groupby(ve).transform("mean")  # only within-video differences matter
        out = pd.DataFrame(dict(feature=names, mean_abs_shap=cen.abs().mean().to_numpy()))
        out["attribute"] = [meta[n]["display"] if n in meta else n for n in names]
        out.sort_values("mean_abs_shap", ascending=False).to_csv(RESULTS / "m2_shap_xgb.csv", index=False)
        dfp.assign(video_id=ve).to_csv(RESULTS / "m2_shap_xgb_values.csv.gz", index=False)
    if "rf" in keep_models:
        m, temp, (Xe, Te, ve, ye, ce) = keep_models["rf"]
        J, K, G = pairs_all(ve)
        sel = rng.choice(len(J), size=min(600, len(J)), replace=False)
        D = pair_matrix(Xe, Te, J[sel], K[sel], G[sel], "global+content")
        phi = shap.TreeExplainer(m.m).shap_values(D, check_additivity=False)
        phi = phi[1] if isinstance(phi, list) else (phi[..., 1] if phi.ndim == 3 else phi)
        pn = [f"diff:{n}" for n in X.columns] + text_feature_names()
        out = pd.DataFrame(dict(feature=pn, mean_abs_shap=np.abs(phi).mean(0)))
        out["attribute"] = [meta[n]["display"] for n in X.columns] + text_feature_names()
        out.sort_values("mean_abs_shap", ascending=False).to_csv(RESULTS / "m2_shap_rf.csv", index=False)


if __name__ == "__main__":
    main()
