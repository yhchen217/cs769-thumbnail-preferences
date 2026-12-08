# Learning Channel-Specific Thumbnail Preferences from YouTube A/B Tests

Code for the CS769 final report by Yuhan Chen and Yujie Ding (University of Wisconsin–Madison).

The data are 22,539 YouTube Test & Compare experiments (57,455 candidate thumbnails, 2,658 gaming
channels). In each experiment the candidates for one video were randomized across viewers, and the
outcome is which candidate was retained. The thumbnails and the arm table are not included in this
repository.

## Where each result comes from

| Report | Scripts |
|---|---|
| Data, attributes (Section 3, 4.2, Appendix A) | `data_prep/common.py`, `data_prep/01_build_arm_table.py` |
| Image embeddings (SigLIP ViT-B/16, CLIP ViT-B/32) | `data_prep/03b_embed_images_siglip.py`, `data_prep/03_embed_images.py`, `prediction/emb_b32tok.py` |
| Shared vs channel-specific effects (Section 5.1–5.2, Figure 2, Table 4) | `attribute_tests/attribute_tests.py` |
| Sparse autoencoders (Section 4.3, 5.3, Figure 3) | `sae/sae_lib.py`, `sae/sae_sweep.py`, `sae/sae_screen.py`, `sae/sae_interp.py`, `sae/sae_cv.py` |
| Prediction ladder, 5-fold cross-fitting (Section 5.4, Table 2) | `prediction/predlib.py`, `prediction/ovn.py`, `prediction/xcv.py`, `prediction/xfeat.py`, `prediction/x15.py` |
| Own-channel memory and per-channel weight shifts, placebo and similar-content controls (Section 5.5, Figure 4) | `prediction/mem_lib.py`, `prediction/mem_cv.py`, `prediction/mem_cv2.py`, `prediction/mem_stage3.py`, `prediction/mem_stage4.py` |
| Content niches | `prediction/x2.py` |
| Forward check (train before 2025-09-15, test after) | `prediction/x11.py` |
| Learning curve | `prediction/x12.py` |
| Hierarchical model with channel random coefficients | `prediction/hbeb.py`, `prediction/fastcl.py` |
| Non-linear learners (boosted trees, MLP) | `data_prep/06_model_trees.py`, `data_prep/07_model_mlp.py` |
| Result tables, figures and extra 5-fold numbers | `prediction/build_report.py`, `paper/paper_extra.py`, `paper/paper_tables.py`, `paper/paper_figures.py` |

## Running

Scripts are run from the data root, the folder that holds the arm table and thumbnails
(`mass22k/`, `infocode/`, `GetThumbnail/`, `cs769_pref/data/`). Intermediate arrays and caches go to
`CACHE_DIR` (default `cache/`). Put `prediction/` and `sae/` on `PYTHONPATH`, for example

```bash
export CACHE_DIR=cache/
export PYTHONPATH=prediction:sae:data_prep
```

`attribute_tests/attribute_tests.py` builds its baseline choice model with helpers from the authors'
separate thumbnail project (`_g_cl_infogap_nested_cov_AB.py`), which are not included. It reproduces
Table 4 to within about .005 in the p-values.

Main packages: numpy, pandas, scipy, statsmodels, scikit-learn, torch, open_clip, xgboost, shap,
matplotlib, Pillow.
