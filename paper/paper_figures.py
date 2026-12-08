"""Figures for the CS769 final report (2026-12-07). Reads saved result tables only; writes PDFs to cs769_pref/paper/figures/.

fig1_example_test        one Test & Compare experiment (three candidates, retained one outlined)
fig2_shared_vs_channel   per attribute: fit improvement from shared terms vs from the channel-specific term
fig3_sae_features        top-activating thumbnails of two SAE features
fig4_channel_gains       log-loss gain of channel information over the shared model (attributes + SigLIP)
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

OUT = "cs769_pref/paper/figures/"; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY, INK = "#0072B2", "#E69F00", "#8a8a8a", "#222222"       # Okabe-Ito pair
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6})

# ---------------------------------------------------------------- fig 1
vid = "MzuWC9bdbNg"; win = 3
fig, axs = plt.subplots(1, 3, figsize=(3.03, 0.78))
for i, ax in enumerate(axs, 1):
    im = Image.open("GetThumbnail/mass/gaming_500k/thumbnails/%s_arm%d.jpg" % (vid, i)).convert("RGB"); im.thumbnail((480, 270))
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(2.0 if i == win else 0.4); s.set_color(ORANGE if i == win else GREY)
    ax.set_xlabel("retained" if i == win else "not retained", fontsize=7, labelpad=2, color=INK)
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.2, wspace=0.06)
fig.savefig(OUT + "fig1_example_test.pdf", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- fig 2
x = pd.read_excel("mass22k/infogap_results/channel_typicality_universal_vs_channel_2026-12-06.xlsx", sheet_name="分组")
x.columns = ["grp", "code", "zh", "en", "cat", "type", "u_b", "u_p", "u_b2", "u_p2", "u_df", "u_pjoint", "c_b", "c_df", "c_p", "dLL_u", "dLL_c", "pos_u_p", "pos_c_p", "pos_grp", "levels"]
x["g"] = x.grp.str[0].astype(int); x = x[x.g <= 3].copy()
short = {"People or characters (count)": "Number of people", "Image–title congruence (CLIP, full image)": "Image–title congruence", "Foreground subject area": "Subject area",
         "Largest subject area": "Largest subject", "Prominent graphic info element": "Graphic info element", "Split / versus composition": "Split-screen layout",
         "Image–thumbnail-text congruence (CLIP)": "Image–text congruence", "Has creator copy text": "Has caption text", "Has an info label": "Has info label",
         "Label contains a number": "Label with number", "Thumbnail-text sentiment (VADER)": "Text sentiment", "Framing of the person": "Person framing",
         "Tease strength": "Curiosity-gap strength", "Value (HSV)": "Value (HSV)", "Words (count)": "Word count", "Characters (count)": "Character count"}
x["lab"] = x.en.map(lambda s: short.get(s, s))
order = pd.concat([x[x.g == 1].sort_values("dLL_u", ascending=False), x[x.g == 3].sort_values("dLL_u", ascending=False), x[x.g == 2].sort_values("dLL_c", ascending=False)])
n = len(order); y = np.arange(n)[::-1]
fig, ax = plt.subplots(figsize=(3.03, 4.25))
ax.barh(y + 0.19, order.dLL_u, height=0.36, color=BLUE, label="Shared terms")
ax.barh(y - 0.19, order.dLL_c, height=0.36, color=ORANGE, label="Channel-specific term")
ax.set_yticks(y); ax.set_yticklabels(order.lab, fontsize=6.6); ax.set_ylim(-0.7, n - 0.3)
ax.set_xlabel("Gain in log-likelihood"); ax.xaxis.grid(True, color="#dddddd", lw=0.5); ax.set_axisbelow(True)
n1, n3 = (order.g == 1).sum(), (order.g == 3).sum()
for cut in (n - n1 - 0.5, n - n1 - n3 - 0.5):
    ax.axhline(cut, color=GREY, lw=0.6, ls=(0, (3, 2)))
xm = ax.get_xlim()[1]
for txt, yy in (("shared only", n - n1), ("both", n - n1 - n3), ("channel-specific only", 0)):      # label sits on the last row of each group
    ax.text(xm, yy, txt, ha="right", va="center", fontsize=6.6, style="italic", color="#444444")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.70), frameon=False, fontsize=6.8, handlelength=1.2, borderaxespad=0.2)
fig.subplots_adjust(left=0.40, right=0.98, top=0.995, bottom=0.085)
fig.savefig(OUT + "fig2_shared_vs_channel.pdf"); plt.close(fig)

# ---------------------------------------------------------------- fig 3  (crop two rows from the saved contact sheet)
SHEET = os.environ.get("SAE_SHEET", __import__("os").environ.get("CACHE_DIR", "cache/") + "sheets/int_siglip_raw_m256_k8_00.jpg")
if os.path.exists(SHEET):
    sh = Image.open(SHEET).convert("RGB"); W = sh.size[0]; tw = W // 10; rows = [(16, 124), (264, 372)]; ncol = 8
    fig, axs = plt.subplots(2, 1, figsize=(6.3, 1.25))
    for ax, (y0, y1), lab in zip(axs, rows, ("(a) verdict-style caption: wins", "(b) ``0 players'' text: loses")):
        ax.imshow(sh.crop((0, y0, tw * ncol, y1))); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0, hspace=0.04)
    fig.savefig(OUT + "fig3_sae_features.pdf", dpi=300); plt.close(fig)
    sh.crop((0, 16, tw * 8, 124)).save(OUT + "fig3a_verdict.jpg", quality=92); sh.crop((0, 264, tw * 8, 372)).save(OUT + "fig3b_zero_players.jpg", quality=92)

# ---------------------------------------------------------------- fig 4
c = pd.read_csv("mass22k/channel_pred_2026-12-06/cv5_results.csv").set_index("model")
items = [("own_h90", "Own-channel memory"), ("chanMAP_siglip", "Per-channel weight shifts"), ("own_h90+chanMAP", "Memory + shifts"), None,
         ("early_h90", "Memory: earlier tests only"), ("late_h90", "Memory: later tests only"), ("gap60_h90", "Memory: tests $\\geq$60 days apart"), None,
         ("SAEattr_mem", "Memory in SAE-feature space"), ("HANDattr_mem", "Memory in attribute space"), ("chanMAP_hand62", "Shifts on attributes"), None,
         ("other", "Similar-content other channels"), ("placebo", "Placebo: another channel")]
fig, ax = plt.subplots(figsize=(3.03, 2.75)); yy = 0; ticks = []; labs = []
for it in items:
    if it is None:
        yy -= 0.5; continue
    r = c.loc[it[0]]; col = GREY if it[0] in ("other", "placebo") else (ORANGE if it[0] in ("SAEattr_mem", "HANDattr_mem", "chanMAP_hand62") else BLUE)
    ax.plot([r.ll_lo * 1e3, r.ll_hi * 1e3], [yy, yy], color=col, lw=1.3); ax.plot(r.ll_gain * 1e3, yy, "o", color=col, ms=4.2, mec="white", mew=0.6)
    ticks.append(yy); labs.append(it[1]); yy -= 1
ax.axvline(0, color=INK, lw=0.6); ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=6.8)
ax.set_xlabel("Log-loss gain ($\\times 10^{-3}$)"); ax.xaxis.grid(True, color="#dddddd", lw=0.5); ax.set_axisbelow(True)
ax.set_ylim(yy + 0.4, 0.7)
fig.subplots_adjust(left=0.50, right=0.98, top=0.99, bottom=0.14)
fig.savefig(OUT + "fig4_channel_gains.pdf"); plt.close(fig)
print("figures written to", OUT, sorted(os.listdir(OUT)))
