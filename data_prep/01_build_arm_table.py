#!/usr/bin/env python3
"""Build the arm table and video table for cs769_pref.

Inputs (Qing, locked versions per CLAUDE.md):
  mass22k/data/gaming_mass22k_cov_browse_tai.csv     arms, 44 attributes, CLIP sim
  infocode/data/mass22k_gap_thumb_v2.csv             thumb gap_exp
  infocode/data/mass22k_info_thumb_code21_epqty_go_dur.csv   thumb event + n_other
  infocode/data/mass22k_gap_title_v3.csv             title gap_exp
  infocode/data/mass22k_info_title_v4_epqty_go_dur.csv       title n_kinds
  cs769_pref/data/descriptions_clean.csv             cleaned descriptions

Outputs:
  cs769_pref/data/arms.csv.gz      one row per arm (raw attributes, not z-scored)
  cs769_pref/data/video_table.csv  one row per video (title, description, title scores)

Run from the Qing root:  .venv/bin/python cs769_pref/scripts/01_build_arm_table.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ATTRS, DATA, ROOT

ARMS_IN = ROOT / "mass22k" / "data" / "gaming_mass22k_cov_browse_tai.csv"
INFO = ROOT / "infocode" / "data"
GAP_THUMB = INFO / "mass22k_gap_thumb_v2.csv"
INFO_THUMB = INFO / "mass22k_info_thumb_code21_epqty_go_dur.csv"
GAP_TITLE = INFO / "mass22k_gap_title_v3.csv"
INFO_TITLE = INFO / "mass22k_info_title_v4_epqty_go_dur.csv"
DESC = DATA / "descriptions_clean.csv"

ID_COLS = ["video_id", "arm", "is_current", "channel_id", "channel_name", "video_title",
           "views", "upload_date", "duration_sec", "test_start", "arm_file"]


def main():
    attr_cols = [a[0] for a in ATTRS] + ["feat_clip_imgfull_title"]
    df = pd.read_csv(ARMS_IN, usecols=lambda c: c in set(ID_COLS + attr_cols),
                     dtype={"video_id": str, "channel_id": str})
    df["is_current"] = df["is_current"].map(lambda x: 1 if str(x).strip().lower() in {"true", "1"} else 0)
    df["arm"] = pd.to_numeric(df["arm"], errors="coerce").astype(int)
    # Same as _g_enet_stability_dim14.load_base: no text -> centroid undefined.
    no_text = df["feat_has_text"] != 1
    df.loc[no_text, ["feat_fx", "feat_fy"]] = np.nan

    gt = pd.read_csv(GAP_THUMB, usecols=["video_id", "arm", "gap_exp"], dtype={"video_id": str})
    gt = gt.rename(columns={"gap_exp": "thumb_gap"})
    it = pd.read_csv(INFO_THUMB, usecols=["video_id", "arm", "event", "n_other"], dtype={"video_id": str})
    it["thumb_info"] = pd.to_numeric(it["event"], errors="coerce").fillna(0) + \
        pd.to_numeric(it["n_other"], errors="coerce").fillna(0)
    it = it[["video_id", "arm", "thumb_info"]]
    for t in (gt, it):
        t["arm"] = pd.to_numeric(t["arm"], errors="coerce").astype(int)
    df = df.merge(gt, on=["video_id", "arm"], how="left").merge(it, on=["video_id", "arm"], how="left")

    gti = pd.read_csv(GAP_TITLE, usecols=["video_id", "gap_exp"], dtype={"video_id": str})
    iti = pd.read_csv(INFO_TITLE, usecols=["video_id", "n_kinds"], dtype={"video_id": str})
    vt = (df.groupby("video_id", as_index=False)
            .agg(channel_id=("channel_id", "first"), channel_name=("channel_name", "first"),
                 title=("video_title", "first"), views=("views", "first"),
                 upload_date=("upload_date", "first"), test_start=("test_start", "first"),
                 n_arms=("arm", "size")))
    vt = vt.merge(gti.rename(columns={"gap_exp": "title_gap"}), on="video_id", how="left")
    vt = vt.merge(iti.rename(columns={"n_kinds": "title_info"}), on="video_id", how="left")
    desc = pd.read_csv(DESC, usecols=["video_id", "desc_clean", "desc_short"], dtype={"video_id": str})
    vt = vt.merge(desc, on="video_id", how="left")
    for c in ("desc_clean", "desc_short"):
        vt[c] = vt[c].fillna("")

    # Sample: >=2 arms, exactly one current, all four scores present (KEEP_FLAT).
    size = df.groupby("video_id")["arm"].transform("size")
    wins = df.groupby("video_id")["is_current"].transform("sum")
    miss_arm = df[["thumb_gap", "thumb_info"]].isna().any(axis=1).groupby(df["video_id"]).transform("any")
    bad_title = set(vt.loc[vt[["title_gap", "title_info"]].isna().any(axis=1), "video_id"])
    keep = (size >= 2) & (wins == 1) & ~miss_arm & ~df["video_id"].isin(bad_title)
    print(f"arms in: {len(df):,}  videos in: {df.video_id.nunique():,}")
    df = df[keep].sort_values(["video_id", "arm"]).reset_index(drop=True)
    vt = vt[vt["video_id"].isin(set(df["video_id"]))].reset_index(drop=True)
    print(f"arms kept: {len(df):,}  videos kept: {len(vt):,}  channels: {vt.channel_id.nunique():,}")
    print(f"videos with a non-empty cleaned description: {(vt.desc_clean.str.len() > 0).sum():,}")

    df.drop(columns=["video_title", "channel_name"]).to_csv(DATA / "arms.csv.gz", index=False)
    vt.to_csv(DATA / "video_table.csv", index=False)
    print("wrote", DATA / "arms.csv.gz", "and", DATA / "video_table.csv")


if __name__ == "__main__":
    main()
