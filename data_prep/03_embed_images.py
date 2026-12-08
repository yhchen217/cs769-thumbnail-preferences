#!/usr/bin/env python3
"""CLIP embeddings of every thumbnail arm and every title (run on the Mac).

Model: open_clip ViT-B-32-quickgelu / openai, the same CLIP that produced
feat_clip_imgfull_title in gaming4000/_g_feats.py. Embeddings are L2-normalised.

Inputs:
  cs769_pref/data/arms.csv.gz, cs769_pref/data/video_table.csv
  GetThumbnail/mass/gaming_500k/thumbnails/<arm_file>
Outputs:
  cs769_pref/data/clip_img_emb.npy     (n_arms, 512) float16, rows follow arms.csv.gz
  cs769_pref/data/clip_title_emb.npy   (n_videos, 512) float16, rows follow video_table.csv
  cs769_pref/data/clip_img_missing.csv arms whose image could not be read (zeros in the array)

Run from the Qing root (about 15–30 min on Apple silicon):
  .venv/bin/python cs769_pref/scripts/03_embed_images.py
Resumable: finished chunks are kept in cs769_pref/data/_clip_chunks/.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from common import DATA, ROOT, load_arms

THUMBS = ROOT / "GetThumbnail" / "mass" / "gaming_500k" / "thumbnails"
CHUNK = 2048
BATCH = 128


def main():
    import open_clip
    import torch
    from PIL import Image

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, pre = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai", cache_dir=str(ROOT / ".clip_cache"))
    tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model = model.to(dev).eval()
    print("device:", dev, flush=True)

    arms = load_arms()
    files = arms["arm_file"].tolist()
    tmp = DATA / "_clip_chunks"
    tmp.mkdir(exist_ok=True)
    missing = []
    t0 = time.time()
    n_chunks = (len(files) + CHUNK - 1) // CHUNK
    for ci in range(n_chunks):
        out = tmp / f"img_{ci:04d}.npy"
        if out.exists():
            continue
        chunk = files[ci * CHUNK:(ci + 1) * CHUNK]
        embs = []
        for b in range(0, len(chunk), BATCH):
            ims, ok = [], []
            for f in chunk[b:b + BATCH]:
                try:
                    ims.append(pre(Image.open(THUMBS / f).convert("RGB")))
                    ok.append(True)
                except Exception:
                    ims.append(torch.zeros(3, 224, 224))
                    ok.append(False)
                    missing.append(f)
            with torch.no_grad():
                e = model.encode_image(torch.stack(ims).to(dev)).float()
                e = e / e.norm(dim=-1, keepdim=True)
            e = e.cpu().numpy()
            e[~np.array(ok)] = 0.0
            embs.append(e)
        np.save(out, np.vstack(embs).astype(np.float16))
        done = min((ci + 1) * CHUNK, len(files))
        print(f"images {done:,}/{len(files):,}  {time.time() - t0:.0f}s", flush=True)
    img = np.vstack([np.load(tmp / f"img_{ci:04d}.npy") for ci in range(n_chunks)])
    np.save(DATA / "clip_img_emb.npy", img)
    missing = [files[i] for i in np.flatnonzero(np.abs(img.astype(np.float32)).sum(1) == 0)]  # also covers resumed chunks
    pd.DataFrame({"arm_file": missing}).to_csv(DATA / "clip_img_missing.csv", index=False)

    vt = pd.read_csv(DATA / "video_table.csv", dtype={"video_id": str})
    titles = vt["title"].fillna("").astype(str).tolist()
    tembs = []
    for b in range(0, len(titles), 512):
        with torch.no_grad():
            e = model.encode_text(tok(titles[b:b + 512]).to(dev)).float()
            e = e / e.norm(dim=-1, keepdim=True)
        tembs.append(e.cpu().numpy())
    np.save(DATA / "clip_title_emb.npy", np.vstack(tembs).astype(np.float16))
    print(f"done: {img.shape} image embeddings, {len(titles):,} titles, {len(missing)} unreadable images")


if __name__ == "__main__":
    main()
