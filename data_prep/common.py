"""Shared paths, attribute lists, design matrix, splits and metrics for cs769_pref.

Layout (relative to Qing root):
  cs769_pref/scripts/   code (run from the Qing root)
  cs769_pref/data/      arm table, embeddings, splits
  cs769_pref/results/   result tables
  cs769_pref/figures/   figures

Set CS769_HOME to run the pipeline from a copy of cs769_pref elsewhere.

Subsample: CS769_MIN_CH_VIDEOS=N (> 0) keeps only channels with >= N videos in
the full arm table and writes results to results/ch{N}/. CS769_SPLITS (default
"split_video,split_channel") picks which splits 05/06/07 run.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(os.environ.get("CS769_HOME", str(Path(__file__).resolve().parents[1])))
ROOT = HOME.parent  # Qing root (only needed by 01 and 03)
DATA = HOME / "data"
MIN_CH_VIDEOS = int(os.environ.get("CS769_MIN_CH_VIDEOS", "0"))
RESULTS = HOME / "results" / (f"ch{MIN_CH_VIDEOS}" if MIN_CH_VIDEOS > 0 else "")
SPLITS = [s for s in os.environ.get("CS769_SPLITS", "split_video,split_channel").split(",") if s]
FIGURES = HOME / "figures"
for _d in (DATA, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 20261025

# The 44 Dim1–4 candidates of mass22k/scripts/_g_enet_stability_dim14.py
# (source_col, display, dimension, is_categorical).
ATTRS = [
    ("feat_brightness", "Brightness", "Image", False),
    ("feat_contrast", "Contrast", "Image", False),
    ("feat_colorfulness", "Colorfulness", "Image", False),
    ("feat_saturation", "Saturation", "Image", False),
    ("feat_value", "Value (HSV V)", "Image", False),
    ("feat_warm_frac", "Warm-color fraction", "Image", False),
    ("feat_edge_density", "Edge density", "Image", False),
    ("feat_n_face_front", "# frontal faces", "Image", False),
    ("feat_n_face_prof", "# profile faces", "Image", False),
    ("feat_face_area", "Face area share", "Image", False),
    ("feat_max_face", "Largest face share", "Image", False),
    ("feat_subj_area", "Subject area share", "Image", False),
    ("tai_subj", "Subject type", "People/layout", True),
    ("tai_n_people", "# people", "People/layout", False),
    ("tai_orient", "Orientation", "People/layout", True),
    ("tai_expr", "Expression", "People/layout", True),
    ("tai_framing", "Framing", "People/layout", True),
    ("tai_style", "Live-action style", "People/layout", False),
    ("tai_split", "Split screen", "People/layout", False),
    ("tai_gcue", "Graphic cue", "Text", False),
    ("tai_box", "Text box", "Text", False),
    ("feat_emoji", "Emoji", "Text", False),
    ("feat_caps", "All caps", "Text", False),
    ("feat_question", "Question mark", "Text", False),
    ("tai_has_copy", "Has copy", "Text", False),
    ("tai_has_label", "Has label", "Text", False),
    ("tai_label_has_number", "Label has number", "Text", False),
    ("feat_sent_tt_vader", "Text sentiment (VADER)", "Text", False),
    ("feat_sent_tt_rob", "Text sentiment (RoBERTa)", "Text", False),
    ("feat_has_text", "Has text", "Text", False),
    ("feat_n_text_blocks", "# text blocks", "Text", False),
    ("feat_n_chars", "# characters", "Text", False),
    ("feat_n_words", "# words", "Text", False),
    ("feat_max_text_h", "Max text height", "Text", False),
    ("feat_text_area", "Text area", "Text", False),
    ("feat_has_digit", "Has digit", "Text", False),
    ("feat_txt_top", "Text at top", "Text form", False),
    ("feat_txt_bottom", "Text at bottom", "Text form", False),
    ("feat_txt_left", "Text at left", "Text form", False),
    ("feat_txt_right", "Text at right", "Text form", False),
    ("feat_fx", "Text centroid x", "Text form", False),
    ("feat_fy", "Text centroid y", "Text form", False),
    ("feat_overlap", "Text over subject", "Text form", False),
    ("tai_text_integrated", "Text integrated", "Text form", False),
]
# Constructs added on top of the 44 (arm level).
EXTRA = [
    ("thumb_gap", "Thumbnail gap (gap_exp)", "Construct", False),
    ("thumb_info", "Thumbnail info (event + n_other)", "Construct", False),
    ("feat_clip_imgfull_title", "CLIP image-title similarity", "Construct", False),
]
ALL_ATTRS = ATTRS + EXTRA
# Video-level scores that go into t_v.
TITLE_SCORES = ["title_gap", "title_info"]


def load_arms() -> pd.DataFrame:
    """Arms sorted by video/arm. `full_row` = row in the full sorted table
    (the row order of the image embeddings from 03/03b)."""
    df = pd.read_csv(DATA / "arms.csv.gz", dtype={"video_id": str, "channel_id": str})
    df = df.sort_values(["video_id", "arm"]).reset_index(drop=True)
    df["full_row"] = np.arange(len(df))
    if MIN_CH_VIDEOS > 0:
        nvid = df.drop_duplicates("video_id")["channel_id"].value_counts()
        df = df[df["channel_id"].isin(nvid[nvid >= MIN_CH_VIDEOS].index)].reset_index(drop=True)
        print(f"channels with >= {MIN_CH_VIDEOS} videos: {df['channel_id'].nunique():,} channels, "
              f"{df['video_id'].nunique():,} videos, {len(df):,} arms", flush=True)
    return df


def design_matrix(df: pd.DataFrame, attrs=ALL_ATTRS):
    """Same preprocessing as _g_enet_stability_dim14.make_design.

    Numeric: structural missing -> 0, then z-score (fx/fy were set to missing
    in 01 when there is no OCR text, as in the old script).
    Categorical: NA is its own level, most common level is the reference.
    Columns with no within-video variation are dropped.
    Returns X (DataFrame), meta (dict col -> display info).
    """
    parts, meta = [], {}
    for src, disp, dim, is_cat in attrs:
        if src not in df.columns:
            continue
        if is_cat:
            s = df[src].astype("object").where(df[src].notna(), "NA").astype(str)
            s = s.replace({"": "NA", "nan": "NA"})
            vc = s.value_counts()
            if len(vc) < 2:
                continue
            ref = vc.index[0]
            dm = pd.get_dummies(s, prefix=src, prefix_sep="=", dtype=float)
            dm = dm.drop(columns=[f"{src}={ref}"])
            for c in dm.columns:
                meta[c] = dict(source=src, display=f"{disp} = {c.split('=', 1)[1]}", dim=dim, ref=ref)
            parts.append(dm)
        else:
            x = pd.to_numeric(df[src], errors="coerce").fillna(0.0).astype(float)
            parts.append(pd.DataFrame({src: x}))
            meta[src] = dict(source=src, display=disp, dim=dim, ref="")
    X = pd.concat(parts, axis=1)
    keep = []
    vid = df["video_id"].to_numpy()
    for c in X.columns:
        sd = X[c].std(ddof=0)
        if sd < 1e-12:
            continue
        X[c] = (X[c] - X[c].mean()) / sd
        dem = X[c] - X[c].groupby(vid).transform("mean")
        if dem.std(ddof=0) > 1e-9:
            keep.append(c)
    X = X[keep]
    meta = {c: meta[c] for c in keep}
    return X, meta


def load_splits() -> pd.DataFrame:
    """video_id, channel_id, split_video, split_channel (train/val/test)."""
    return pd.read_csv(DATA / "splits.csv", dtype={"video_id": str, "channel_id": str})


def load_text_features(video_ids, n_pca: int = 32, include_scores: bool = True) -> np.ndarray:
    """t_v = [PCA(SBERT(title + description)), title gap z, title info z].

    PCA is fit on all videos (unsupervised, no labels), then each column is
    z-scored. Rows follow `video_ids`. include_scores=False drops the two
    hand-coded title scores (model 3 uses SBERT PCs only).
    """
    emb = np.load(DATA / "text_emb.npy")
    ids = pd.read_csv(DATA / "text_emb_ids.csv", dtype={"video_id": str})["video_id"].tolist()
    pos = {v: i for i, v in enumerate(ids)}
    from sklearn.decomposition import PCA

    Z = PCA(n_components=n_pca, random_state=SEED).fit_transform(emb)
    Z = (Z - Z.mean(0)) / Z.std(0)
    vt = pd.read_csv(DATA / "video_table.csv", dtype={"video_id": str}).set_index("video_id")
    sc = vt[TITLE_SCORES].astype(float)
    sc = (sc - sc.mean()) / sc.std(ddof=0)
    rows = [pos[v] for v in video_ids]
    if not include_scores:
        return Z[rows].astype(np.float32)
    return np.hstack([Z[rows], sc.loc[list(video_ids)].to_numpy()]).astype(np.float32)


def text_feature_names(n_pca: int = 32):
    return [f"text_pc{i + 1}" for i in range(n_pca)] + TITLE_SCORES


def group_index(video_ids: np.ndarray):
    """Contiguous group ids (arms must be sorted by video)."""
    _, inv = np.unique(video_ids, return_inverse=True)
    starts = np.r_[0, np.flatnonzero(video_ids[1:] != video_ids[:-1]) + 1]
    return starts, np.diff(np.r_[starts, len(video_ids)])


def choice_metrics(scores: np.ndarray, y: np.ndarray, video_ids: np.ndarray) -> dict:
    """Winner accuracy and mean log-loss of a within-video softmax over scores."""
    starts, sizes = group_index(video_ids)
    acc, ll, rand_acc, rand_ll = [], [], [], []
    for a, n in zip(starts, sizes):
        s = scores[a:a + n].astype(float)
        yy = y[a:a + n]
        s = s - s.max()
        p = np.exp(s) / np.exp(s).sum()
        w = int(np.argmax(yy))
        top = np.flatnonzero(s == s.max())
        acc.append(1.0 / len(top) if w in top else 0.0)  # ties split evenly
        ll.append(-np.log(max(p[w], 1e-12)))
        rand_acc.append(1.0 / n)
        rand_ll.append(np.log(n))
    return dict(
        n_videos=len(starts),
        accuracy=float(np.mean(acc)),
        log_loss=float(np.mean(ll)),
        random_accuracy=float(np.mean(rand_acc)),
        random_log_loss=float(np.mean(rand_ll)),
    )


def fit_temperature(scores: np.ndarray, y: np.ndarray, video_ids: np.ndarray) -> float:
    """Scale t that minimises val log-loss of softmax(t * scores)."""
    grid = np.exp(np.linspace(np.log(0.01), np.log(100), 81))
    best = min(grid, key=lambda t: choice_metrics(t * scores, y, video_ids)["log_loss"])
    return float(best)


def pad_choice_sets(X: np.ndarray, video_ids: np.ndarray, y: np.ndarray):
    """Arms (sorted by video) -> padded (n_videos, max_arms, p) array.

    Returns Xp (input dtype, zeros in padding), mask (bool, True = real arm),
    win (int64 index of the winning arm within each video), starts.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    starts, sizes = group_index(np.asarray(video_ids))
    n, J = len(starts), int(sizes.max())
    Xp = np.zeros((n, J, X.shape[1]), dtype=X.dtype)
    mask = np.zeros((n, J), dtype=bool)
    win = np.zeros(n, dtype=np.int64)
    for g, (a, k) in enumerate(zip(starts, sizes)):
        Xp[g, :k] = X[a:a + k]
        mask[g, :k] = True
        win[g] = int(np.argmax(y[a:a + k]))
    return Xp, mask, win, starts


def channel_profile(A: np.ndarray, arm_ch: np.ndarray, arm_fit: np.ndarray, query_ch: np.ndarray) -> np.ndarray:
    """Round 2: per-channel mean z̄_c of the arm rows A over the arms in arm_fit
    (winners and losers alike, no labels). Returns one row per entry of
    query_ch; channels with no fitting arms get the global mean, 0."""
    A = np.asarray(A, dtype=np.float64)
    df = pd.DataFrame(A[arm_fit])
    means = df.groupby(arm_ch[arm_fit]).mean()
    out = means.reindex(query_ch).to_numpy()
    return np.nan_to_num(out, nan=0.0)


def channel_topic_profile(video_ids, ch_video: np.ndarray, video_fit: np.ndarray, n_pca: int = 32) -> np.ndarray:
    """Round 3: channel topic profile s_c, the mean over the channel's videos in
    video_fit (no labels) of the SBERT title+description PCs of t_v (same PCA-32,
    z-scored as in load_text_features). One row per entry of video_ids; channels
    with no fitting videos get the global mean, 0."""
    Z = load_text_features(video_ids, n_pca=n_pca, include_scores=False).astype(np.float64)
    means = pd.DataFrame(Z[video_fit]).groupby(ch_video[video_fit]).mean()
    out = means.reindex(ch_video).to_numpy()
    return np.nan_to_num(out, nan=0.0)

