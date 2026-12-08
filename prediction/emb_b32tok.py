"""CLIP ViT-B/32 (OpenAI weights, local cache) on the whole 16:9 frame squashed to 224x224.
Saves: tokens entering the last two transformer blocks (50 x 768, float16, memmap), pooled projected vector (512), 3x3 grid of projected patch tokens (9 x 512)."""
import os, sys, pickle, time
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, open_clip
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
torch.set_num_threads(int(os.environ.get("NT", "6")))
S = __import__("os").environ.get("CACHE_DIR", "cache/"); D = "GetThumbnail/mass/gaming_500k/thumbnails/"
A = pickle.load(open(S + "pred_data.pkl", "rb"))["A"]; fns = [f"{v}_arm{a}.jpg" for v, a in zip(A.video_id, A.arm)]
NMAX = int(os.environ.get("NMAX", "0")) or len(fns); fns = fns[:NMAX]
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", cache_dir=".clip_cache"); model.eval(); V = model.visual
mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32); std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
def load(fn):
    try:
        im = Image.open(D + fn).convert("RGB").resize((224, 224), Image.BICUBIC); return ((np.asarray(im, np.float32) / 255 - mean) / std).transpose(2, 0, 1), True
    except Exception: return np.zeros((3, 224, 224), np.float32), False
bf = getattr(V.transformer, "batch_first", False); nb = len(V.transformer.resblocks); print("blocks", nb, "batch_first", bf, flush=True)
@torch.no_grad()
def run(x):
    x = V.conv1(x); x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([V.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], 1) + V.positional_embedding.to(x.dtype); x = V.ln_pre(x)
    if not bf: x = x.permute(1, 0, 2)
    for i, blk in enumerate(V.transformer.resblocks):
        if i == nb - 2: mid = (x if bf else x.permute(1, 0, 2)).clone()
        x = blk(x)
    if not bf: x = x.permute(1, 0, 2)
    x = V.ln_post(x); pooled = x[:, 0] @ V.proj; pt = (x[:, 1:] @ V.proj).reshape(-1, 7, 7, 512)
    cuts = [(0, 3), (2, 5), (4, 7)]; grid = torch.stack([pt[:, a:b, c:d].mean((1, 2)) for a, b in cuts for c, d in cuts], 1)
    return mid, pooled, grid
N = len(fns); full = NMAX == len(A)
tok = np.lib.format.open_memmap(S + ("b32_mid_tokens.npy" if full else "b32_mid_tokens_test.npy"), mode="w+", dtype=np.float16, shape=(N, 50, 768))
P = np.zeros((N, 512), np.float32); G = np.zeros((N, 9, 512), np.float16); ok = np.zeros(N, bool); t0 = time.time(); B = 128
with ThreadPoolExecutor(4) as ex:
    for s in range(0, N, B):
        r = list(ex.map(load, fns[s:s + B])); x = torch.from_numpy(np.stack([a for a, _ in r])); mid, pooled, grid = run(x)
        tok[s:s + B] = mid.numpy().astype(np.float16); P[s:s + B] = pooled.numpy(); G[s:s + B] = grid.numpy().astype(np.float16); ok[s:s + B] = [b for _, b in r]
        if (s // B) % 50 == 0: print("%d / %d  %.0fs  %.1f img/s" % (s + B, N, time.time() - t0, (s + B) / (time.time() - t0)), flush=True)
tok.flush()
if full: np.save(S + "b32sq_pooled.npy", P); np.save(S + "b32sq_grid.npy", G); np.save(S + "b32sq_ok.npy", ok)
# check against the model's own forward
with torch.no_grad(): ref = V(torch.from_numpy(np.stack([load(f)[0] for f in fns[:4]])))
print("max abs diff vs model forward: %.2e; missing %d; total %.0fs" % (float((ref - torch.from_numpy(P[:4])).abs().max()), int((~ok).sum()), time.time() - t0))
