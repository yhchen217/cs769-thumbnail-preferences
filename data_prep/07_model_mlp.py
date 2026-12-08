#!/usr/bin/env python3
"""Model 3: black box, no hand-made attributes. CLIP embeddings + MLP.

Score of arm j in video v:
    s_vj = MLP([e_vj, c_v, e_vj * c_v, t_v, h_channel])
    P(j wins | v) = softmax_j(s_vj)
  e_vj      CLIP image embedding of the thumbnail (512, from 03_embed_images.py)
  c_v       CLIP text embedding of the title (512); e * c lets the net match image to title
  t_v       SBERT title + description PCs only (no hand-coded title gap/info, unlike models 1–2)
  h_channel learned 16-d channel vector (channels with < 5 training videos and
            unseen channels share the zero vector)

Anything constant within a video cancels in the softmax, so c_v, t_v and
h_channel only matter through interactions with e_vj inside the MLP.

Variants: image only; image+content; image+channel+content.
Grid (picked on validation log-loss, early stopping on validation):
  hidden layers {1, 2} x width {128, 256} x dropout {0.1, 0.3}.
Refit on train+val for the chosen number of epochs, reported once on test.

Encoder: CS769_ENCODER=clip (default, 512-d, 03_embed_images.py) or siglip
(768-d, 03b_embed_images_siglip.py); image and title embeddings both come from it.

Outputs: m3_mlp_metrics_<encoder>.csv, m3_mlp_tuning_<encoder>.csv
(the CLIP run also writes the same tables as m3_mlp_metrics.csv / m3_mlp_tuning.csv)
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import (SPLITS, DATA, RESULTS, SEED, choice_metrics, group_index, load_arms, load_splits,
                    load_text_features, pad_choice_sets)

torch.set_num_threads(int(os.environ.get("CS769_N_JOBS", os.cpu_count() or 1)))
GRID = [dict(layers=l, width=w, dropout=d) for l in (1, 2) for w in (128, 256) for d in (0.1, 0.3)]
VARIANTS = ["image", "image+content", "image+channel+content"]
MAX_EPOCHS, PATIENCE, BATCH, LR, WD = 80, 6, 256, 1e-3, 1e-4
MIN_CH_VIDEOS = 5
ENCODER = os.environ.get("CS769_ENCODER", "clip").lower()
assert ENCODER in ("clip", "siglip"), ENCODER
CH_DIM = 16


class Net(nn.Module):
    def __init__(self, d_in, layers, width, dropout, n_ch):
        super().__init__()
        mods, d = [], d_in + (CH_DIM if n_ch else 0)
        for _ in range(layers):
            mods += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        mods.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*mods)
        self.ch = nn.Embedding(n_ch + 1, CH_DIM, padding_idx=0) if n_ch else None

    def forward(self, F, ch):
        if self.ch is not None:
            F = torch.cat([F, self.ch(ch)[:, None, :].expand(-1, F.shape[1], -1)], -1)
        return self.mlp(F).squeeze(-1)


def loss_fn(s, mask, win):
    s = s.masked_fill(~mask, -1e9)
    return nn.functional.cross_entropy(s, win)


def evaluate(net, F, mask, win, ch):
    net.eval()
    with torch.no_grad():
        s = net(F, ch).masked_fill(~mask, -1e9)
        ll = float(loss_fn(s, mask, win))
    sm = s.numpy()[mask.numpy()]
    y = np.zeros(mask.shape)
    y[np.arange(len(win)), win.numpy()] = 1
    vid = np.repeat(np.arange(len(win)), mask.numpy().sum(1))
    return ll, choice_metrics(sm, y[mask.numpy()], vid)


def train(F, mask, win, ch, n_ch, hp, val=None, epochs=None):
    torch.manual_seed(SEED)
    net = Net(F.shape[2], hp["layers"], hp["width"], hp["dropout"], n_ch)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    n = len(win)
    best, best_ep, bad, state = np.inf, 0, 0, None
    for ep in range(epochs or MAX_EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for b in range(0, n, BATCH):
            i = perm[b:b + BATCH]
            opt.zero_grad()
            loss_fn(net(F[i], ch[i]), mask[i], win[i]).backward()
            opt.step()
        if val is not None:
            ll, _ = evaluate(net, *val)
            if ll < best - 1e-4:
                best, best_ep, bad = ll, ep + 1, 0
                state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if state is not None:
        net.load_state_dict(state)
    return net, best_ep


def main():
    arms = load_arms()
    vids = arms["video_id"].to_numpy()
    starts, sizes = group_index(vids)
    video_order = vids[starts]
    img = np.load(DATA / f"{ENCODER}_img_emb.npy")[arms["full_row"].to_numpy()].astype(np.float32)
    ttl = np.load(DATA / f"{ENCODER}_title_emb.npy").astype(np.float32)
    vt = pd.read_csv(DATA / "video_table.csv", dtype={"video_id": str}, usecols=["video_id"])
    tpos = {v: i for i, v in enumerate(vt["video_id"])}
    ttl_v = ttl[[tpos[v] for v in video_order]]
    Tv = load_text_features(video_order, include_scores=False)  # no hand-coded scores in the black box
    ttl_arm = np.repeat(ttl_v, sizes, axis=0)
    T_arm = np.repeat(Tv, sizes, axis=0)
    feats = {
        "image": img,
        "image+content": np.hstack([img, ttl_arm, img * ttl_arm, T_arm]),
    }
    feats["image+channel+content"] = feats["image+content"]
    y = arms["is_current"].to_numpy()
    ch_video = arms["channel_id"].to_numpy()[starts]
    sp = load_splits().set_index("video_id").loc[video_order]

    rows, tuning = [], []
    for split in SPLITS:
        lab = sp[split].to_numpy()
        for variant in VARIANTS:
            Fp, mask, win, _ = pad_choice_sets(feats[variant], vids, y)
            Fp, mask, win = torch.as_tensor(Fp), torch.as_tensor(mask), torch.as_tensor(win)
            use_ch = "channel" in variant

            def codes_for(fit_mask):
                if not use_ch:
                    return torch.zeros(len(ch_video), dtype=torch.long), 0
                cnt = pd.Series(ch_video[fit_mask]).value_counts()
                keep = cnt[cnt >= MIN_CH_VIDEOS].index
                pos = {c: i + 1 for i, c in enumerate(keep)}
                return torch.as_tensor([pos.get(c, 0) for c in ch_video]), len(keep)

            def sub(idx, ch):
                idx = torch.as_tensor(np.flatnonzero(idx))
                return Fp[idx], mask[idx], win[idx], ch[idx]

            ch, n_ch = codes_for(lab == "train")
            tr, va = sub(lab == "train", ch), sub(lab == "val", ch)
            best = None
            for hp in GRID:
                t0 = time.time()
                net, ep = train(*tr, n_ch, hp, val=va)
                ll, r = evaluate(net, *va)
                tuning.append(dict(split=split, variant=variant, **hp, epochs=ep,
                                   val_log_loss=r["log_loss"], val_accuracy=r["accuracy"]))
                print(f"  [{split}] {variant:22s} {hp} ep={ep} val ll={r['log_loss']:.4f} "
                      f"acc={r['accuracy']:.4f} ({time.time() - t0:.0f}s)", flush=True)
                if best is None or r["log_loss"] < best[0]:
                    best = (r["log_loss"], hp, ep)
            _, hp, ep = best
            trv = np.isin(lab, ["train", "val"])
            ch, n_ch = codes_for(trv)
            tv, te = sub(trv, ch), sub(lab == "test", ch)
            net, _ = train(*tv, n_ch, hp, epochs=max(ep, 1))
            _, r = evaluate(net, *te)
            r.update(model=f"M3 {ENCODER.upper() if ENCODER == 'clip' else 'SigLIP'} + MLP", encoder=ENCODER, split=split, variant=variant, hyperparams=str({**hp, "epochs": ep}))
            rows.append(r)
            print(f"[{split}] TEST {variant:22s} acc={r['accuracy']:.4f} ll={r['log_loss']:.4f}", flush=True)
            for suf in ([f"_{ENCODER}", ""] if ENCODER == "clip" else [f"_{ENCODER}"]):
                pd.DataFrame(rows).to_csv(RESULTS / f"m3_mlp_metrics{suf}.csv", index=False)
                pd.DataFrame(tuning).to_csv(RESULTS / f"m3_mlp_tuning{suf}.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
