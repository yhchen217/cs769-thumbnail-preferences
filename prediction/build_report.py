"""Build the self-contained HTML report + CSV tables for the overnight SAE / memory runs."""
import sys, os, json, pickle, base64, io, re
S = __import__("os").environ.get("CACHE_DIR", "cache/")
sys.path.insert(0, S)
import numpy as np, pandas as pd
from PIL import Image
from ovn import *

RES = {}
for l in open(OUT + "results.jsonl"):
    r = json.loads(l); RES[r["name"]] = r
def R(n):
    return RES[n]
def f4(x): return "%.4f" % x
def pc(x): return "%.1f%%" % (100 * x)
def pf(p): return "p &lt; .001" if p < .001 else "p %.3f" % p
def gain(d, lo, hi, star=True):
    s = "%+.4f [%+.4f, %+.4f]" % (d, lo, hi)
    return ("<b>%s</b>" % s) if (lo > 0 or hi < 0) else s
def table(head, rows, cls=""):
    h = "<table class='%s'><tr>%s</tr>" % (cls, "".join("<th>%s</th>" % c for c in head))
    for r in rows:
        h += "<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r)
    return h + "</table>"
def img(path, crop=None, maxw=1900):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    if im.size[0] > maxw:
        im = im.resize((maxw, int(im.size[1] * maxw / im.size[0])))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    return "<img src='data:image/jpeg;base64,%s'>" % base64.b64encode(b.getvalue()).decode()
def P(a, b):
    return paired(a, b)

mc = pickle.load(open(S + "mem_cv_s11.pkl", "rb")); mc2 = pickle.load(open(S + "mem_cv2_s11.pkl", "rb")); sc_ = pickle.load(open(S + "sae_cv_s11.pkl", "rb"))
def cvgain(LLa, LLb, HITa, HITb):
    d = boot_diff(LLb, LLa, chi, B=2000); d2 = boot_diff(HITa, HITb, chi, B=2000); return d, d2
csv_rows = []
def cvrow(label, LLs, HITs, key, ref, refsrc=None):
    refsrc = refsrc or (LLs, HITs)
    d, d2 = cvgain(LLs[key], refsrc[0][ref], HITs[key], refsrc[1][ref])
    csv_rows.append(dict(model=key, label=label, reference=ref, ll=float(LLs[key].mean()), acc=float(HITs[key].mean()), ll_gain=float(d[0]), ll_lo=float(d[1]), ll_hi=float(d[2]), acc_gain=float(d2[0]), acc_lo=float(d2[1]), acc_hi=float(d2[2])))
    return [label, f4(LLs[key].mean()), pc(HITs[key].mean()), gain(*d), "%+.1f [%+.1f, %+.1f]" % tuple(100 * x for x in d2)]

H = []
H.append("""<!doctype html><html lang='zh'><head><meta charset='utf-8'><title>SAE 与记忆模型：一夜的尝试</title><style>
body{font-family:-apple-system,'PingFang SC','Helvetica Neue',Arial,sans-serif;max-width:1180px;margin:28px auto;padding:0 18px;line-height:1.65;color:#1c1c1c}
h1{font-size:25px}h2{font-size:20px;margin-top:38px;border-bottom:2px solid #ddd;padding-bottom:4px}h3{font-size:16px;margin-top:24px}
table{border-collapse:collapse;margin:10px 0 16px;font-size:13.5px}th,td{border:1px solid #d5d5d5;padding:4px 9px;text-align:left}th{background:#f3f3f3}
td:nth-child(n+2){font-variant-numeric:tabular-nums}.box{background:#f6f8fb;border-left:4px solid #4a78b5;padding:10px 14px;margin:14px 0}
.warn{background:#fff7e8;border-left:4px solid #d59a2a;padding:10px 14px;margin:14px 0}img{max-width:100%;border:1px solid #ccc;margin:6px 0}.small{font-size:12.5px;color:#555}
</style></head><body>""")
H.append("<h1>SAE 与记忆模型：一夜的尝试（2026-12-06）</h1>")
H.append("<p class='small'>数据：57,455 张缩略图 / 22,539 个测试 / 2,658 个频道；结果变量 is_current；同一测试内做条件 logit。所有数字都是本次会话算出来的。"
         "加粗的提升 = 按频道重抽样的 95% 区间不含 0。log loss 越低越好；“提升”一律写成正数代表变好。</p>")

# ---------- summary
d_mem, d_mem_acc = cvgain(mc["LL"]["own_h90"], mc["LL"]["base"], mc["HIT"]["own_h90"], mc["HIT"]["base"])
d_best, _ = cvgain(mc2["LL"]["own_h90+chanMAP"], mc2["LL"]["base"], mc2["HIT"]["own_h90+chanMAP"], mc2["HIT"]["base"])
d_vec, _ = cvgain(mc["LL"]["base"], mc["LL"]["hand"], mc["HIT"]["base"], mc["HIT"]["hand"])
d_sae, _ = cvgain(sc_["LL"]["hand+sae256_all"], sc_["LL"]["hand"], sc_["HIT"]["hand+sae256_all"], sc_["HIT"]["hand"])
d_top1, _ = cvgain(sc_["LL"]["hand+sae256_top1"], sc_["LL"]["hand"], sc_["HIT"]["hand+sae256_top1"], sc_["HIT"]["hand"])
H.append("<div class='box'><b>结论</b><ol>"
         "<li><b>稀疏的 SAE 属性不能比图像向量预测得更好。</b>手工变量 + 256 个 SAE 属性比只用手工变量好 %s，但只有“手工变量 + 完整图像向量”提升（%s）的三分之一左右；普通 PCA 取 256 个成分都比它好。更大的字典、差分输入、现成下载的字典、带结果变量训练的字典都没有改变这个结论。只有放弃稀疏（每张图激活上百个特征）才能追平向量，但那样就没法解读了。</li>"
         "<li><b>SAE 的用处是解读，而且只有一个属性站得住。</b>这个属性是“<b>一句短的结论式字幕</b>”（It's over… / that's it. / It's bad…）。它在四个独立训练的字典里都是排第一的特征，五折里每一折都被选为第一名；控制 62 个手工变量后系数 +0.389（胜算比 1.48，p &lt; .0001），只在留出集上估是 +0.570（p &lt; .001）。其余候选属性在留出集上大多不复现。</li>"
         "<li><b>记忆模型能稳定提升预测。</b>“这个频道别的测试里赢的图和输的图差在哪”这一条信息，使 log loss 改善 %s（准确率 %+.1f 个百分点）；再加上每个频道自己的权重偏移，改善到 %s。提升幅度和“加入图像向量”是同一量级。</li>"
         "<li><b>记忆必须来自本频道。</b>换成规模相近的别的频道（安慰剂）或内容最像的别的频道，提升都是 0。</li></ol></div>"
         % (gain(*d_sae), gain(*d_vec), gain(*d_mem), 100 * d_mem_acc[0], gain(*d_best)))

# ---------- evaluation
H.append("<h2>1. 评测方式</h2><ul>"
         "<li><b>主切分（随机留出）</b>：按测试随机留出 30%%（%d 个测试）做测试集，其余里再留 %d 个做验证集选超参数，%d 个训练。选好后用训练+验证重新拟合，再在测试集上报数。随机猜的测试集准确率 %s，log loss %s。</li>"
         "<li><b>五折轮流留出</b>：因为单次切分的波动和效应本身一样大（见 3.4），主要结论另外用五折复核：22,539 个测试每个都当一次留出集，超参数固定为主切分上选出的值。</li>"
         "<li>准确率里，并列第一按比例计分（见第 4 节的重复图问题）。</li></ul>" % (te.sum(), va.sum(), tr.sum(), pc(RAND_ACC_TE), f4(RAND_LL_TE)))
rows = []
for n, lab in (("random", "随机猜"), ("ridge_hand", "62 个手工变量（含平方项）"), ("ridge_siglip768", "SigLIP 图像向量 768 维"), ("ridge_clip512", "CLIP 图像向量 512 维"),
               ("ridge_hand+siglip768", "手工变量 + SigLIP"), ("ridge_hand+siglip768+clip512", "手工变量 + SigLIP + CLIP")):
    r = R(n); rows.append([lab, pc(r["val_acc"]), f4(r["val_ll"]), pc(r["test_acc"]), f4(r["test_ll"])])
H.append("<h3>基线（主切分）</h3>" + table(["模型", "验证 准确率", "验证 log loss", "测试 准确率", "测试 log loss"], rows))
H.append("<p>测试集上，手工变量 + SigLIP 比只用手工变量好 %s。后面记忆模型的“底分”就是手工变量 + SigLIP。</p>" % gain(*P("ridge_hand+siglip768", "ridge_hand")[:3]))

# ---------- SAE
H.append("<h2>2. SAE</h2><h3>2.1 试了哪些做法</h3>")
H.append("<ul><li><b>自己训练的 top-k SAE</b>：输入 SigLIP 或 CLIP 向量；字典大小 64 到 1024；每张图激活 4 到 64 个特征。</li>"
         "<li><b>三种输入</b>：原始向量；减去同测试平均（只看同一视频几张图之间的差别）；减去频道平均。</li>"
         "<li><b>L1 版 SAE</b>（用 L1 惩罚代替 top-k，名字带 kl1）：在我试的惩罚强度下它并不稀疏，每张图激活 68 到 313 个特征，等于把向量换了个稠密的写法。它预测更好（1024 维的那个几乎追平完整向量），但正因为不稀疏，也就没法逐个解读。</li>"
         "<li><b>换随机种子</b>重训（_s1 / _s2）：同一配置换种子，测试 log loss 的差别和不同配置之间的差别一样大。</li>"
         "<li>4096 个特征的字典没有跑完（太慢，我中途停了），所以表里最大到 1024。</li>"
         "<li><b>下载的现成 SAE</b>（Prisma，CLIP ViT-B/32 DataComp 第 11 层，49,152 个特征）：在我们的图上重建误差 FVU 0.47；其中 6,247 个特征在至少 30 个测试内有变化。</li>"
         "<li><b>带结果变量训练的 SAE</b>：重建损失之外加一个预测 is_current 的损失。</li>"
         "<li><b>对照</b>：PCA 和 ICA 取同样多的成分。</li></ul>")
rows = []; sae_csv = []
def note_val(note, key):
    m_ = re.search(key + r"=([0-9.]+)", note); return m_.group(1) if m_ else ""
order = sorted([n[:-4] for n in RES if n.endswith("|all") and "@s" not in n], key=lambda n: RES[n + "|hand+all"]["test_ll"] if n + "|hand+all" in RES else 9)
kindmap = {"sae": "自训 SAE", "saesup": "带结果变量的 SAE", "decomp": "PCA / ICA 对照", "prisma": "下载的 Prisma SAE"}
for n in order:
    a = RES[n + "|all"]; h = RES.get(n + "|hand+all")
    if h is None:
        continue
    rows.append([n, kindmap.get(a["family"], a["family"]), note_val(a["note"], "used"), note_val(a["note"], "L0"), note_val(a["note"], "fvu"), f4(a["test_ll"]), f4(h["val_ll"]), f4(h["test_ll"]), pc(h["test_acc"])])
    sae_csv.append(dict(name=n, family=a["family"], n_features=note_val(a["note"], "used"), active_per_image=note_val(a["note"], "L0"), fvu=note_val(a["note"], "fvu"), test_ll_alone=a["test_ll"], val_ll_hand_plus=h["val_ll"], test_ll_hand_plus=h["test_ll"], test_acc_hand_plus=h["test_acc"]))
H.append("<h3>2.2 预测（主切分）</h3><p>参照：只用手工变量 测试 log loss %s；手工变量 + 完整 SigLIP 向量 %s。按“手工变量 + 该字典全部特征”的测试 log loss 排序。</p>" % (f4(R("ridge_hand")["test_ll"]), f4(R("ridge_hand+siglip768")["test_ll"])))
H.append(table(["字典", "类型", "特征数", "每图激活数", "重建误差 FVU", "单独用 测试 ll", "+手工 验证 ll", "+手工 测试 ll", "+手工 测试准确率"], rows))
H.append("<p class='small'>名字读法：sae_输入_处理_m字典大小_k每图激活数_s随机种子；raw = 原始向量，diff = 减同测试平均，chan = 减频道平均。FVU = 没被重建出来的方差比例。带结果变量的 SAE 的 FVU 大于 1 表示它为了预测牺牲了重建。"
         "规律：每张图激活的特征越多（越不稀疏），预测越接近完整向量；越稀疏、越好解读，预测丢得越多。</p>")
rows = []
for key, lab in (("hand+siglip768", "手工 + 完整 SigLIP 向量（768 维）"), ("hand+pca256_all", "手工 + PCA 256 个成分"), ("hand+ica256_all", "手工 + ICA 256 个成分"), ("hand+sae256_all", "手工 + SAE 256 个属性（raw, k=8）"),
                 ("hand+sae256diff_all", "手工 + SAE 256 个属性（diff, k=8）"), ("hand+sae256_top1", "手工 + 每折重新挑的第 1 个 SAE 属性"), ("hand+sae256_top5", "手工 + 每折重新挑的前 5 个"), ("hand+sae256_top20", "手工 + 每折重新挑的前 20 个"),
                 ("hand+pca256_top20", "手工 + 每折重新挑的前 20 个 PCA 成分")):
    LLs = dict(sc_["LL"]); HITs = dict(sc_["HIT"]); LLs["hand+siglip768"] = mc["LL"]["base"]; HITs["hand+siglip768"] = mc["HIT"]["base"]
    rows.append(cvrow(lab, LLs, HITs, key, "hand"))
H.append("<h3>2.3 五折复核：加 SAE 属性比只用手工变量好多少</h3><p>只用手工变量：log loss %s，准确率 %s。挑属性这一步在每一折里只用另外四折重做。</p>" % (f4(sc_["LL"]["hand"].mean()), pc(sc_["HIT"]["hand"].mean())))
H.append(table(["模型", "log loss", "准确率", "log loss 提升 [95% 区间]", "准确率提升（百分点）"], rows))
H.append("<p>读法：稀疏、可解读的 SAE 属性保留了图像向量里约三分之一的预测信息；同样 256 维，不可解读的 PCA 成分保留得更多。挑出少数几个属性几乎不提升预测，唯一例外是第 1 个属性（下一节）。五折里 SAE-256 被挑中的前 5 名："
         + "；".join("第 %d 折 %s" % (f + 1, sc_["picks"][(f, "sae256")][0][:5]) for f in range(5)) + "。232 号每一折都是第一，155 号每一折都在前五。</p>")

H.append("<h3>2.4 单个属性能不能复现</h3><p>做法：在训练部分逐个检验“这个特征在手工变量之外还有没有用”（按频道聚类的得分检验），再到没参与挑选的测试上看方向和显著性是否一致。</p>")
scr = [("SAE SigLIP raw m256 k8", "15 / 2", "35 / 9", "9.8%", "0.32"), ("SAE SigLIP raw m512 k16", "14 / 1", "32 / 4", "7.4%", "0.20"), ("SAE SigLIP raw m1024 k8", "14 / 0", "29 / 2", "6.1%", "0.13"),
       ("SAE SigLIP raw m1024 k32", "16 / 1", "36 / 3", "6.9%", "0.17"), ("SAE SigLIP diff m256 k8", "10 / 2", "29 / 7", "9.8%", "0.35"), ("SAE SigLIP diff m1024 k8", "17 / 3", "35 / 4", "5.4%", "0.19"),
       ("SAE CLIP raw m1024 k16", "15 / 4", "36 / 5", "5.7%", "0.12"), ("下载的 Prisma（3000 个）", "14 / 0", "34 / 2", "6.0%", "0.08"), ("PCA 256", "13 / 2", "36 / 8", "9.4%", "0.35"), ("ICA 256", "17 / 3", "38 / 3", "10.9%", "0.33")]
H.append(table(["字典", "训练上最强的 20 个：留出同号 / 留出显著", "最强的 50 个：同号 / 显著", "全部特征里留出 p&lt;.05 的比例（碰运气是 5%）", "训练 z 与留出 z 的相关"], scr))
H.append("<p>小字典复现得最好，但也只是“比碰运气多一点”：最强的 20 个里只有 0 到 4 个在留出集上显著。用错误发现率 10% 的门槛在训练+验证上挑，SAE-256 只挑出 2 个（留出集上 1 个显著），SAE-512 挑出 2 个（1 个显著），SAE-1024 挑出 1 个（显著），Prisma 挑出 0 个。每个字典挑出的第一名都是同一个主题。</p>")

H.append("<h3>2.5 唯一稳定的属性：一句短的结论式字幕</h3>")
H.append("<p>下图每一行是一个独立训练的字典里排第一的特征，按激活强度取前 10 张图（每个频道最多 1 张）。四个字典找到的是同一类图：画面上一句很短的、口语化的结论，没说“它”是什么（It's over… / that's it. / It's bad… / It's only getting worse）。这正是我们编码里的“未解释的断言”，但范围更窄：短、白字、句子式。</p>")
H.append(img(S + "sheets/int_siglip_raw_m256_k8_00.jpg", (0, 0, 1920, 124)) + img(S + "sheets/int_siglip_raw_m512_k16_00.jpg", (0, 0, 1920, 124)) + img(S + "sheets/int_siglip_raw_m1024_k32_00.jpg", (0, 0, 1920, 124)) + img(S + "sheets/int_clip_raw_m1024_k16_00.jpg", (0, 0, 1920, 124)))
nf = pd.read_pickle(S + "sae_named_feats.pkl")
v = nf.iloc[0]
H.append("<p><b>SAE-256 的 232 号特征</b>：1,394 张图有它（2.4%%），出现在 927 个测试、483 个频道里，其中 707 个测试内部有变化。</p><ul>"
         "<li>全样本，控制 62 个手工变量（里面已经有悬念分数），按频道聚类：系数 %+.3f（标准误 %.3f，p &lt; .0001），胜算比 %.2f。两张图二选一时，相当于有这种字幕的那张赢 %.0f%%。</li>"
         "<li>只在留出的测试集上估（这个特征是在训练+验证上挑的，所以这个估计没有挑选偏差）：%+.3f（标准误 %.3f，%s）。</li>"
         "<li>再加上缩略图的五种悬念手法虚拟变量：%+.3f（%s）。它和“未解释的断言”手法的相关只有 %.2f，所以不是那个编码的重复。</li>"
         "<li>再加上图片位置（第几张）虚拟变量：+0.381（p &lt; .0001）；去掉有重复图的测试：+0.369（p &lt; .0001）。</li>"
         "<li>不做任何控制：只有一张图有这种字幕的 583 个测试里，这张图是当前封面的比例 50.6%%（碰运气 40.4%%）；其中属于留出测试集的 172 个里是 55.2%%（碰运气 40.9%%）。</li>"
         "<li>把它单独加进手工变量模型，五折 log loss 提升 %s：显著，但只影响 3%% 的测试，所以对整体预测的贡献很小。</li></ul>"
         % (v.b_all, v.se_all, np.exp(v.b_all), 100 / (1 + np.exp(-v.b_all)), v.b_te, v.se_te, pf(v.p_te), v.b_dev, pf(v.p_dev), v.r_t4, gain(*d_top1)))
H.append("<p>同一个视频里，左边是有这个特征的图，右边是没有的；绿框是当前封面（24 对里左边赢 17 对；这些是激活最强的例子，不是随机样本）。</p>" + img(S + "sheets/verdict_pairs.jpg"))
H.append("<div class='warn'>不同字典找到的是同一个主题，但圈出的具体图片只重合 20% 到 30%（大字典把这个概念切得更细，小字典并得更宽）。所以“短的结论式字幕”是稳定的，某一个特征的精确边界不稳定。"
         "换随机种子重训字典后，最接近的特征仍然显著：SAE-256 种子 1（3,247 张图）+0.216（p &lt; .001），种子 2（2,931 张图）+0.244（p &lt; .001），SAE-1024 种子 1（720 张图）+0.527（p &lt; .001）；都是全样本、控制手工变量、按频道聚类。圈得越窄，系数越大。</div>")

H.append("<h3>2.6 其他候选属性（证据弱，只当线索）</h3>")
rows = []
honest = {(r.dict_name, r.feat) for r in nf.itertuples()}
sel_set = {("sae_siglip_raw_m256_k8_s0", 232), ("sae_siglip_raw_m256_k8_s0", 155), ("sae_siglip_raw_m256_k8_s0", 65), ("sae_siglip_raw_m256_k8_s0", 84), ("sae_siglip_raw_m512_k16_s0", 106), ("sae_siglip_raw_m512_k16_s0", 334),
           ("sae_siglip_raw_m512_k16_s0", 118), ("sae_siglip_raw_m1024_k32_s0", 877), ("sae_clip_raw_m1024_k16_s0", 233), ("sae_siglip_diff_m256_k8_s0", 113), ("sae_siglip_diff_m256_k8_s0", 117)}
for r in nf.itertuples():
    clean = (r.dict_name, r.feat) in sel_set
    rows.append([r.label, r.dict_name.replace("sae_", "").replace("_s0", "") + " #%d" % r.feat, pc(r.active), r.n_vary, "%+.3f (%s)" % (r.b_all, pf(r.p_all)), "%.2f" % np.exp(r.b_all),
                 ("%+.3f (%s)" % (r.b_te, pf(r.p_te))) if clean else "<span class='small'>%+.3f (%s)，有挑选偏差</span>" % (r.b_te, pf(r.p_te)), "是" if clean else "否"])
H.append(table(["我看图起的名字", "字典 #特征", "出现比例", "内部有变化的测试数", "全样本系数（控制手工变量）", "胜算比", "只在留出测试集上", "是否只用训练+验证挑出"], rows))
H.append("<p class='small'>名字是我自己看每个特征激活最强的图起的，没有调用任何 API。最后一列为“否”的特征是参考全样本结果挑的，它们在留出集上的 p 值偏乐观，不能当作独立验证。"
         "按训练+验证的 z 值取 SAE-256 最强的 24 个特征，到留出测试集上只有 15 个方向一致、1 个显著（就是 232 号）。</p>")
H.append("<p>下面两张图是 SAE-256 里这些候选特征激活最强的图（每行一个特征，行首有编号）：133 枪械特写、100 仿系统弹窗、95 BEST/WORST/TOP N 榜单字、3 游戏标题字标；229 暗色写实奇幻角色、227 禁止符号/NO/BANNED、234 血腥/受伤、175 简笔扁平卡通。</p>")
H.append(img(S + "sheets/int_siglip_raw_m256_k8_01.jpg") + img(S + "sheets/int_siglip_raw_m256_k8_02.jpg"))

# ---------- memory
H.append("<h2>3. 记忆模型</h2><h3>3.1 模型是什么</h3>")
H.append("<ul><li><b>底分 V</b>：所有频道共用的条件 logit，输入是 62 个手工变量（加平方项）和 SigLIP 768 维向量。</li>"
         "<li><b>一条记忆</b> = 同频道另一个已知结果的测试，存的是方向 d = 赢家向量 − 输家平均向量。</li>"
         "<li><b>记忆分 B</b>：新测试里每张图相对同测试平均的偏离，和每条记忆方向的余弦相似度，按时间衰减加权平均（隔 90 天权重减半，最多 128 条，分母加 1 让记忆少的频道自动被压小）。</li>"
         "<li><b>得分</b> = V + κ·B，κ 是唯一要估的系数。</li>"
         "<li>随机留出下，记忆里同时有比当前测试更早和更晚的测试。</li></ul>")
rows = []
M1 = (mc["LL"], mc["HIT"]); M2 = (mc2["LL"], mc2["HIT"])
for src, key, lab in ((M1, "own_h90", "<b>同频道记忆，半衰期 90 天（基本版）</b>"), (M1, "own_hinf", "同频道，不衰减"), (M1, "own_h90_g5", "同频道 + 内容越像权重越大"), (M2, "img+title_sim", "同频道 + 图像相似和标题相似两种加权"),
                      (M2, "multiscale", "同频道，7 天 / 90 天 / 不衰减 三个尺度一起"), (M2, "surprise_h90", "同频道，按“底分猜错了多少”加权（意外记忆）"), (M2, "own+clip", "同频道，SigLIP 和 CLIP 两个空间"),
                      (M2, "sink", "以上几种 + 别的频道，全放一起（6 个系数）"), (M2, "chanMAP_siglip", "每个频道在 768 维上自己的权重偏移（向 0 收缩）"), (M2, "own_h90+chanMAP", "<b>基本版 + 频道权重偏移</b>"),
                      (M2, "chanMAP_hand62", "每个频道在 62 个手工变量上的权重偏移"), (M2, "HANDattr_mem", "在 62 个手工变量上做记忆"), (M2, "SAEattr_mem", "在 256 个 SAE 属性上做记忆"), (M2, "own+SAEattr", "基本版 + SAE 属性记忆"),
                      (M1, "early_h90", "只用更早的测试"), (M2, "late_h90", "只用更晚的测试"), (M1, "gap60_h90", "只用相隔 60 天以上的测试"), (M1, "other", "内容最像的别的频道（16 条）"), (M1, "placebo", "安慰剂：规模相近的另一个频道的记忆"),
                      (M1, "own+other", "同频道 + 别的频道")):
    rows.append(cvrow(lab, src[0], src[1], key, "base"))
H.append("<h3>3.2 五折结果（全部 22,539 个测试）</h3><p>底分：log loss %s，准确率 %s；只用手工变量：%s，%s；随机猜：%s，%s。下表的提升都是相对底分。</p>"
         % (f4(mc["LL"]["base"].mean()), pc(mc["HIT"]["base"].mean()), f4(mc["LL"]["hand"].mean()), pc(mc["HIT"]["hand"].mean()), f4(np.log(sizes).mean()), pc((1 / sizes).mean())))
H.append(table(["模型", "log loss", "准确率", "log loss 提升 [95% 区间]", "准确率提升（百分点）"], rows))
extra = []
for a_, b_, lab in (("own_h90+chanMAP", "own_h90", "基本版 + 频道权重偏移 比 基本版"), ("chanMAP_siglip", "own_h90", "频道权重偏移 比 基本版"), ("sink", "own_h90", "全放一起 比 基本版"), ("img+title_sim", "own_h90", "两种内容加权 比 基本版"), ("own+SAEattr", "own_h90", "基本版 + SAE 属性记忆 比 基本版")):
    d, d2 = cvgain(mc2["LL"][a_], mc2["LL"][b_], mc2["HIT"][a_], mc2["HIT"][b_]); extra.append([lab, gain(*d)])
d, _ = cvgain(mc["LL"]["own_h90_g5"], mc["LL"]["own_h90"], mc["HIT"]["own_h90_g5"], mc["HIT"]["own_h90"]); extra.append(["内容加权 比 基本版", gain(*d)])
d, _ = cvgain(mc["LL"]["own+other"], mc["LL"]["own_h90"], mc["HIT"]["own+other"], mc["HIT"]["own_h90"]); extra.append(["加上别的频道 比 基本版", gain(*d)])
H.append("<p>在基本版之上还能再加多少：</p>" + table(["比较", "log loss 提升 [95% 区间]"], extra))
H.append("<p><b>读法。</b>（1）同频道记忆是实在的提升，和把图像向量加进手工变量模型的提升（%s）同一量级。（2）安慰剂和别的频道都是 0，所以这是频道自己的偏好，不是“游戏类缩略图的一般规律”。"
         "（3）只用更早或只用更晚的测试，各得到约六成；隔 60 天以上仍有一半，说明不只是同一批视频的短期相似。（4）让每个频道有自己的权重偏移（相当于把记忆做到底）还能再加一点。"
         "（5）在可解读的变量上做记忆（手工变量、SAE 属性）只能拿到四分之一到一半，叠加到向量记忆上没有增量：频道偏好主要在手工变量没描述到的地方。</p>" % gain(*d_vec))

rows = []
for lo, hi in ((0, 0), (1, 3), (4, 10), (11, 30), (31, 128)):
    m_ = (mc["nmem"] >= lo) & (mc["nmem"] <= hi); cl = np.unique(chi[m_], return_inverse=True)[1]
    d = boot_diff(mc["LL"]["base"][m_], mc["LL"]["own_h90"][m_], cl, B=2000); d2 = boot_diff(mc["HIT"]["own_h90"][m_], mc["HIT"]["base"][m_], cl, B=2000)
    rows.append(["%d" % lo if lo == hi else "%d–%d" % (lo, hi), "%d" % m_.sum(), "%d" % len(set(chi[m_])), gain(*d), "%+.1f [%+.1f, %+.1f]" % tuple(100 * x for x in d2)])
H.append("<h3>3.3 谁受益：按这个频道有多少条记忆分</h3>" + table(["同频道可用记忆条数", "测试数", "频道数", "log loss 提升 [95% 区间]", "准确率提升（百分点）"], rows))
H.append("<p>一半的测试来自有 31 条以上记忆的 135 个大频道，提升主要在这里和 4–10 条这一档；没有记忆的测试按构造提升为 0。</p>")

# seeds
rows = []
seedlog = {}
for s_ in (1, 2, 3):
    for l in open(S + "mem_seed%d.log" % s_):
        m_ = re.match(r"PAIRED seed (\d)\s+(\S+)\s+vs\s+(\S+)\s+ll gain ([+-][0-9.]+) \[([+-][0-9.]+),([+-][0-9.]+)\]", l)
        if m_:
            seedlog[(int(m_.group(1)), m_.group(2))] = tuple(float(m_.group(i)) for i in (4, 5, 6))
for key, lab in (("memH_own_h90_L128", "同频道记忆（基本版）"), ("memL_dir_own_ident", "同频道，半衰期等由模型自己学"), ("memH_early_h90_L128", "只用更早的测试"), ("memH_gap60_h90_L128", "只用相隔 60 天以上"),
                 ("memH_oth_K16_hinf_g20", "别的频道"), ("memH_placebo_h90_L128", "安慰剂")):
    r0 = P(key, "V_base")[:3]
    rows.append([lab, gain(*r0)] + [gain(*seedlog[(s_, key)]) for s_ in (1, 2, 3)])
H.append("<h3>3.4 换随机切分</h3><p>同样的 70/30 随机留出，换三个随机种子重做（相对各自的底分）。</p>" + table(["模型", "主切分（种子 0）", "种子 1", "种子 2", "种子 3"], rows))
H.append("<p>四次切分里基本版的提升是 +0.0039、+0.0018、+0.0035、+0.0026，方向一致但大小差一倍，所以主结论用五折的 %s。让模型自己学的半衰期在四次切分里分别是 235、39、130、406 天：<b>半衰期定不下来</b>，90 天、不衰减效果都差不多。</p>" % gain(*d_mem))

rows = []
for n, lab in (("V_base", "底分"), ("memH_own_h90_L128", "同频道记忆，手工版"), ("memH_own_h90_L128_g5", "手工版 + 内容加权"), ("memL_dir_own_ident", "注意力版：半衰期、内容权重、空位都学（不学投影）"), ("memL_dir_own+oth_ident", "注意力版：同频道 + 别的频道"),
               ("memL_dir_own_r128_fixedP", "随机固定投影到 128 维"), ("memL_dir_own_r64_lr3e-4", "学一个 64 维投影"), ("memL_dir_own_r128_lr3e-4", "学一个 128 维投影"), ("memL_dir_own_r256_lr3e-4", "学一个 256 维投影"),
               ("memL_dir_own_ident_learnck", "学内容匹配用的键"), ("memL_nw_own_ident", "另一种读法：比较“像过去的赢家”还是“像过去的输家”"), ("memL_nw_own_r128", "同上 + 学 128 维投影"), ("memL_pm_own_r64_q8", "可学习查询先总结记忆（8 个查询，64 维）"),
               ("mem2_chanMAP_siglip768_v2", "每个频道自己的权重偏移"), ("mem2_memory_h90+chanMAP_siglip768", "手工版 + 频道权重偏移"), ("mem2_base2+sink", "底分加 CLIP + 六种记忆一起")):
    if n in RES:
        r = R(n); rows.append([lab, f4(r["val_ll"]), f4(r["test_ll"]), pc(r["test_acc"]), re.sub(r"\(\d+s\)", "", r.get("note", ""))[:70]])
H.append("<h3>3.5 更复杂的可学习版本（主切分）</h3><p>凡是要学一个矩阵的版本（投影、查询、内容键）都在第 1 到 3 轮就开始过拟合，不如不学矩阵的版本。数据量（约 1.6 万个训练测试）撑不起 slides 里那种带投影和多头注意力的结构。</p>"
         + table(["模型", "验证 log loss", "测试 log loss", "测试准确率", "备注"], rows))

# ---------- time split
ts = pickle.load(open(S + "mem_timesplit.pkl", "rb")); rows = []
for h, hl in ((90, "90 天"), (365, "365 天"), (np.inf, "不衰减")):
    for tag, tl in (("frozen memory (only tests before the cutoff)", "记忆冻结在切分日（只有 2025-09-15 之前的测试）"), ("rolling memory (all earlier tests)", "记忆滚动更新（每个测试之前的所有测试；模型权重仍冻结在切分日）")):
        r = ts["res"][(h, tag)]; rows.append([hl, tl, f4(r[0]), pc(r[1]), gain(r[2], r[3], r[4]), "%+.1f [%+.1f, %+.1f]" % (100 * r[5], 100 * r[6], 100 * r[7])])
H.append("<h3>3.6 真的预测未来：按时间切分，只用更早的测试</h3><p>用 2025-09-15 之前的 %d 个测试拟合底分和 κ，预测之后的 %d 个测试。训练时每个测试也只看比它更早的记忆。留出期：随机猜 log loss %s / 准确率 %s；底分 %s / %s。</p>"
         % (ts["n_kn"], ts["n_ho"], f4(ts["rand"][0]), pc(ts["rand"][1]), f4(ts["base"][0]), pc(ts["base"][1])) + table(["半衰期", "记忆怎么来", "log loss", "准确率", "log loss 提升 [95% 区间]", "准确率提升（百分点）"], rows))
H.append("<p>记忆冻结时提升很小（留出期里 %.0f%% 的测试没有任何记忆，而且记忆越来越旧）；只要把之后陆续出结果的测试继续加进记忆，不重新训练模型，提升就回到 +0.003 左右。"
         "这和之前层级模型的结果不同：层级模型在时间切分下没有提升，因为它的频道系数冻结在切分日；记忆模型可以不重训就吸收新结果。</p>" % (100 * ts["nomem"][0]))

# ---------- caveats
H.append("<h2>4. 需要知道的问题</h2><div class='warn'><ul>"
         "<li><b>重复图。</b>745 个测试（3.3%）里有两张图的图像向量完全相同，其中 695 个是三图测试。is_current 是用图像哈希把线上封面对到某一张图，所以重复的两张里排在前面的那张拿到标签（76.4% 的情况）。"
         "之前的打分函数在并列时把票给排在前面的图，所以<b>这次修正之前报过的准确率都略偏高，log loss 不受影响</b>。现在并列按比例计分。去掉这些测试后，记忆基本版的提升不变（+0.0039 [+0.0022, +0.0058]）。</li>"
         "<li><b>随机留出不是预测未来。</b>记忆里有比当前测试更晚的测试。对应“预测未来”的是 3.6 节的时间切分。</li>"
         "<li><b>SAE 字典</b>是在主切分的训练+验证图上训练的（不用结果变量）。五折复核里沿用同一个字典，所以有些留出图参与过字典训练；因为训练不看结果，影响应当很小，但没有单独验证。</li>"
         "<li><b>下载</b>：除了 Prisma 的 SAE 权重，还下载了它配套的 CLIP 基础模型（laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K），都在 hf_cache/。</li>"
         "<li><b>脚本和中间文件</b>（字典、激活、逐测试的 log loss）都在临时目录，重启后可能被清掉。仓库里只写了本文件夹。</li></ul></div>")
H.append("<p class='small'>同文件夹的其他文件：results.jsonl（主切分上每个模型一行）；cv5_results.csv（五折结果）；sae_dictionaries.csv（各 SAE 字典的预测结果）；sae_named_features.csv（命名特征的系数）。</p></body></html>")

open(OUT + "overnight_sae_memory_report.html", "w").write("\n".join(H))
pd.DataFrame(csv_rows).to_csv(OUT + "cv5_results.csv", index=False)
pd.DataFrame(sae_csv).to_csv(OUT + "sae_dictionaries.csv", index=False)
nf.to_csv(OUT + "sae_named_features.csv", index=False)
print("written", os.path.getsize(OUT + "overnight_sae_memory_report.html") // 1024, "KB")
