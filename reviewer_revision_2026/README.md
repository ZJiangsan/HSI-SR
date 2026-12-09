# Drones peer-review revision analyses (9 December 2026)

This folder documents the updated analysis for manuscript **drones-4759183**, “Registration-Free Fusion of Independently Acquired UAV RGB and Hyperspectral Imagery for Field-Scale Wheat Phenotyping”.

**Study design**: the spectral encoder and decoder are pretrained on unlabeled low-resolution Mjolnir spectra and remain frozen during guide mapping. The RGB-only and RGB+802 guide mappers are optimized **per field/acquisition case**, without direct high-resolution 40-band targets. The mapper is transductive: reconstruction uses unlabeled observations from the evaluation field. Sony RGB and reference-derived Mjolnir 802.320-nm guidance are not explicitly registered pixelwise.

## Revised experiments and reporting

- **Spectral reconstruction**: reference is the native 40-band HR Mjolnir product; LR-HSI was synthesized by Gaussian filtering (sigma=0.5) and eightfold downsampling. 40-band comparison over an identical plot-and-valid mask of **996,608 pixels**. Results for RGB-only, RGB+802, CNMF and bicubic are archived in `reconstruction_comparison.csv`.
- **Reconstruction seed sensitivity**: RGB+802 mapper initializations 0, 1, 2; common-mask errors in `rgb802_reconstruction_seeds.csv`. These are not supervised neural prediction seeds.
- **Wheat traits**: 148 sections nested within 50 parent plots. Supervised ResTrans21 was rerun with 5 outer GroupKFold parent-plot-held-out folds; checkpoint selection and scaling use development data alone. Three supervised seeds: 42, 43, 44. The original up-to-20,000-epoch per-epoch Adam-reset supervised protocol is historical, **not** the corrected protocol.
- **PLSR**: nested parent-plot-grouped cross-validation for each input representation; pooled outer-test results as reported in manuscript Table 6 are transcribed to `plsr_pooled_oof_r2.csv`. PLSR was not rerun for every neural seed.
- **Paired bootstrap**: `scripts/paired_plsr_bootstrap.py` samples entire parent plots (10,000 draws) using exactly aligned out-of-fold section predictions. Requires raw OOF predictions generated on Trinity; those private/large data products are not included.
- **Figure 3**: `scripts/reproduce_drones_figure3.py` reads saved reconstructions (no retraining) to produce visual comparisons, 39-band SAM maps excluding 802.320 nm, and single-band maps at 548.079 and 933.823 nm. Color composite uses native 653.282/548.079/460.410 nm channels (R/G/B). The example crop is 300 x 300 pixels at processed 0.10 m sampling.

## Reproduction examples

```bash
python reviewer_revision_2026/scripts/reproduce_drones_figure3.py \
  --crop 300 300 300 300 \
  --output ~/DronesFigure3Reproduced/Figure3_reproduced.png

python reviewer_revision_2026/scripts/paired_plsr_bootstrap.py \
  --input ~/DronesRevision2026/all_oof_predictions.csv \
  --output ~/DronesRevision2026/paired_plsr_bootstrap.csv \
  --nboot 10000
```

The Figure 3 script has been smoke-tested with synthetic HDF5 data, and the user has reproduced the panel structure on the saved field cubes. The bootstrap script is archived source; do not interpret its presence as proof that the included CSV summaries were recomputed here. The full Trinity rerun workflows reside in separate local research bundles (`Drones_Clean_Rerun_2026`, `Drones_Complete_Reviewer_Revision_Tools`) and are **not yet fully incorporated in this Git repository**. To regenerate all claims, retain original field files, original reconstruction checkpoints, and the completed Trinity run outputs.

**Interpretation notes**: the reference-derived 802-nm guide is not an independently acquired sensor band; exclusion of that band from the SAM metric does not remove its correlated information from nearby bands. Plot-held-out supervised evaluation does not imply the upstream mapper has unseen-field generalization. The CNMF output was numerically normalized from stored 8-bit values before error evaluation; CNMF and bicubic outputs were scored using the same reference mask and definitions, without claiming identical fusion forward-model assumptions. The artificial 10-by-10 tile layout has boundary effects.
