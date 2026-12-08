"""Contact sheets of the thumbnails that activate a feature most (one row per feature), plus hand-variable correlates."""
import sys, os
sys.path.insert(0, __import__("os").environ.get("CACHE_DIR", "cache/"))
import numpy as np
from PIL import Image, ImageDraw
from ovn import *

TH = "GetThumbnail/mass/gaming_500k/thumbnails/"
FILES = [f"{v}_arm{a}.jpg" for v, a in zip(A.video_id, A.arm)]
CH_ARM = chi[g]
os.makedirs(S + "sheets", exist_ok=True)


def top_arms(z, k=10, per_channel=1):
    o = np.argsort(-z); seen = {}; out = []
    for i in o:
        if z[i] <= 0:
            break
        c = CH_ARM[i]
        if seen.get(c, 0) >= per_channel:
            continue
        seen[c] = seen.get(c, 0) + 1; out.append(int(i))
        if len(out) >= k:
            break
    return out


def row_image(arms, label, k=10, w=192, h=108):
    im = Image.new("RGB", (w * k, h + 16), "white"); d = ImageDraw.Draw(im); d.text((3, 2), label, fill="black")
    for j, a in enumerate(arms[:k]):
        try:
            t = Image.open(TH + FILES[a]).convert("RGB").resize((w, h)); im.paste(t, (j * w, 16))
        except Exception:
            pass
    return im


def make_sheets(Z, feats, labels, prefix, per_sheet=5, k=10):
    """Z: [n_arms, m] array or scipy sparse; feats: list of column ids; labels: list of str"""
    paths = []; rows = []
    for f, lab in zip(feats, labels):
        z = np.asarray(Z[:, f].todense()).ravel() if hasattr(Z, "todense") else Z[:, f]
        rows.append(row_image(top_arms(z, k), lab, k))
    for s in range(0, len(rows), per_sheet):
        grp = rows[s:s + per_sheet]; W = grp[0].size[0]; Ht = sum(r.size[1] for r in grp)
        sh = Image.new("RGB", (W, Ht), "white"); y0 = 0
        for r in grp:
            sh.paste(r, (0, y0)); y0 += r.size[1]
        p = S + "sheets/%s_%02d.jpg" % (prefix, s // per_sheet); sh.save(p, quality=80); paths.append(p)
    return paths


def hand_correlates(z, top=4):
    """hand variables most correlated with the feature across arms"""
    zc = (z > 0).astype(float); zc = zc - zc.mean(); Hc = H - H.mean(0)
    r = (Hc * zc[:, None]).sum(0) / np.sqrt((Hc ** 2).sum(0) * (zc ** 2).sum() + 1e-12)
    o = np.argsort(-np.abs(r))[:top]
    return ", ".join("%s %+.2f" % (hn[j].replace("feat_", "").replace("_z", ""), r[j]) for j in o)
