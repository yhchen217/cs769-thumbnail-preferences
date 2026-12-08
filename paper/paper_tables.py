"""Appendix tables for the CS769 final report (2026-12-07). Reads saved result tables only; writes LaTeX to cs769_pref/paper/tables/.

app_attributes.tex       the 62 attribute columns by group
app_shared_channel.tex   per attribute: shared terms and channel-specific term (from channel_typicality_universal_vs_channel_2026-12-06.xlsx)
app_ladder.tex           each representation alone and with channel information (from results/paper_2026-12-07/extra_5fold.csv)
app_sae.tex              decompositions of the SigLIP embedding added to the attributes (from channel_pred_2026-12-06/cv5_results.csv)
"""
import os
import numpy as np, pandas as pd

OUT = "cs769_pref/paper/tables/"; os.makedirs(OUT, exist_ok=True)
def esc(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("–", "--").replace("≥", "$\\geq$").replace("_", "\\_")
def pf(p):
    return "" if pd.isna(p) else ("$<$.001" if p < .001 else ("%.3f" % p).lstrip("0"))
def bf(b, nd=3):
    return "" if pd.isna(b) else ("$%+.*f$" % (nd, b))

x = pd.read_excel("mass22k/infogap_results/channel_typicality_universal_vs_channel_2026-12-06.xlsx", sheet_name="分组")
x.columns = ["grp", "code", "zh", "en", "cat", "type", "u_b", "u_p", "u_b2", "u_p2", "u_df", "u_pjoint", "c_b", "c_df", "c_p", "dLL_u", "dLL_c", "pos_u_p", "pos_c_p", "pos_grp", "levels"]
x["g"] = x.grp.str[0].astype(int)
CAT = {"颜色": "Image statistics", "人物": "People", "构图": "Composition", "文字": "Printed text", "语义": "Semantics"}
TYP = {"连续": "cont.", "有/无": "binary", "多类别": "categ."}
x["en"] = x.en.replace({"Tease strength": "Curiosity-gap strength"})
coded = lambda c: c.startswith("tai_") or c in ("GAP", "INFO")

# ---- attribute list
L = ["\\begin{table}[h]\n\\centering\\small\n\\begin{tabular}{@{}p{0.26\\columnwidth}p{0.68\\columnwidth}@{}}\n\\toprule\nGroup & Attributes \\\\\n\\midrule"]
for zh, en in CAT.items():
    s = x[x.cat == zh]
    L.append("%s & %s \\\\[2pt]" % (en, "; ".join(esc(r.en) + ("$^{\\dagger}$" if coded(r.code) else "") for r in s.itertuples())))
L.append("\\bottomrule\n\\end{tabular}\n\\caption{The 62 attribute columns. Categorical attributes are split into indicator columns, and continuous attributes also enter squared. $^{\\dagger}$ Coded by a vision--language or language model. The others are computed from pixels, detectors, OCR and embedding similarities.}\n\\label{tab:applist}\n\\end{table}")
open(OUT + "app_attributes.tex", "w").write("\n".join(L) + "\n")

# ---- shared vs channel-specific, all attributes
GRP = {1: "Shared only", 2: "Channel-specific only", 3: "Both", 4: "Neither"}
L = ["\\begin{table*}[p]\n\\centering\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n & & \\multicolumn{3}{c}{Shared terms} & \\multicolumn{2}{c}{Channel-specific term} & \\multicolumn{2}{c}{Gain in log-lik.} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\nAttribute & Type & $b$ & $b_{\\text{sq}}$ & joint $p$ & coef. & $p$ & shared & channel \\\\"]
for gi in (1, 3, 2, 4):
    s = x[x.g == gi].sort_values("dLL_u" if gi in (1, 3) else "dLL_c", ascending=False)
    L.append("\\midrule\n\\multicolumn{9}{@{}l}{\\textit{%s}} \\\\" % GRP[gi])
    for r in s.itertuples():
        L.append("%s & %s & %s & %s & %s & %s & %s & %.1f & %.1f \\\\" % (esc(r.en), TYP[r.type], bf(r.u_b), bf(r.u_b2), pf(r.u_pjoint), bf(r.c_b), pf(r.c_p), r.dLL_u, r.dLL_c))
L.append("\\bottomrule\n\\end{tabular}\n\\caption{Shared and channel-specific effects for every attribute (18,795 tests, 686 channels, channel-clustered standard errors). Shared terms are the attribute ($b$) and, if continuous, its square ($b_{\\text{sq}}$). The channel-specific term is negative when deviating from the channel's usual level loses (continuous attributes) and positive when the attribute wins more on channels that use it more (binary attributes). Categorical attributes are tested jointly over their levels. Groups use $p<.05$, unadjusted.}\n\\label{tab:appattr}\n\\end{table*}")
open(OUT + "app_shared_channel.tex", "w").write("\n".join(L) + "\n")

# ---- representation ladder with channel information
e = pd.read_csv("cs769_pref/results/paper_2026-12-07/extra_5fold.csv"); A = e[e.block == "A"].set_index("model")
def g(model):
    r = A.loc[model]; return "$%.4f$ {\\scriptsize[%.4f, %.4f]}" % (r.gain, r.lo, r.hi)
L = ["\\begin{table*}[t]\n\\centering\\scriptsize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Shared model} & \\multicolumn{3}{c}{Log-loss gain from channel information [95\\% interval]} & With both \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(l){7-7}\nRepresentation & Log loss & Acc. & + memory & + shifts & + memory + shifts & Acc. \\\\\n\\midrule"]
for n in ("attributes", "CLIP B/32", "SigLIP", "attributes + CLIP B/32", "attributes + SigLIP", "SigLIP + CLIP B/32"):
    lab = n.replace("attributes", "Attributes").replace("CLIP B/32", "CLIP ViT-B/32")
    L.append("%s & %.4f & %.1f & %s & %s & %s & %.1f \\\\" % (lab, A.loc[n].ll, 100 * A.loc[n].acc, g(n + " | + memory"), g(n + " | + shifts"), g(n + " | + memory + shifts"), 100 * A.loc[n + " | + memory + shifts"].acc))
L.append("\\bottomrule\n\\end{tabular}\n\\caption{Each representation alone and with channel information (five-fold cross-fitting, all 22,539 tests; chance log loss 0.9158, accuracy 40.8\\%). The memory and the shifts are always computed in SigLIP embedding space, whatever the shared model uses, which is why their gains are similar across rows. Gains are relative to the shared model in the same row.}\n\\label{tab:appladder}\n\\end{table*}")
open(OUT + "app_ladder.tex", "w").write("\n".join(L) + "\n")

# ---- decompositions of the embedding
c = pd.read_csv("mass22k/channel_pred_2026-12-06/cv5_results.csv").set_index("model")
rows = [("hand+siglip768", "Full embedding (768)"), ("hand+pca256_all", "256 principal comp."), ("hand+ica256_all", "256 independent comp."),
        ("hand+sae256_all", "256 SAE features"), ("hand+sae256diff_all", "256 SAE features$^{a}$"),
        ("hand+sae256_top1", "Top SAE feature$^{b}$"), ("hand+sae256_top5", "Top 5 SAE features$^{b}$"), ("hand+sae256_top20", "Top 20 SAE features$^{b}$")]
L = ["\\begin{table}[t]\n\\centering\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\nAdded to attributes & Log loss & Gain [95\\% interval] \\\\\n\\midrule"]
for k, lab in rows:
    r = c.loc[k]; L.append("%s & %.4f & $%.4f$ {\\scriptsize[%.4f, %.4f]} \\\\" % (lab, r.ll, r.ll_gain, r.ll_lo, r.ll_hi))
L.append("\\bottomrule\n\\end{tabular}\n\\caption{What is added to the attribute model (log loss 0.9133) by different decompositions of the SigLIP embedding, under five-fold cross-fitting. Sparse features are easier to interpret than principal components but keep less of the predictive signal. $^{a}$ Input centred within test. $^{b}$ Reselected within each fold.}\n\\label{tab:appsae}\n\\end{table}")
open(OUT + "app_sae.tex", "w").write("\n".join(L) + "\n")
print("tables written:", sorted(os.listdir(OUT)))
