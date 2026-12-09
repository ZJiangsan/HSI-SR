# Manuscript-aligned analysis package — Drones 4759183

This workspace combines the *applicable original reconstruction code* with the *newer revision evaluation and plotting tools*, while separating the older supervised study from the revised five-outer-plot evaluation. The historical scripts are preserved byte-for-byte in [../legacy/scripts](../legacy/scripts).

## Layout

```text
manuscript_2026/
  run.py                          # one command for checks/figure/bootstrap
  scripts/
    base/                         # unchanged applicable legacy reconstruction and data prep
    revision/                     # Figure 3 regeneration and paired plot-bootstrap
  results/                        # archived revised manuscript numerical summary CSVs
  README.md
```

## What can be reproduced from this repository

**Summary verification** `python manuscript_2026/run.py verify` validates that the common mask, 3-seed RMSE/MAE/SAM, CNMF/bicubic comparisons, and five PLSR rows match the archived published numerical summaries, checking numerical consistency and bootstrap seed statistics. This is a summary-data consistency check, not a rerun from original HDF5 or training data.

**Figure 3** `python manuscript_2026/run.py figure3 --crop 300 300 300 300` calls the saved-cube visualization script. It requires the three genuine/reconstructed HDF5 cubes and the Sony RGB guide, defaulting to the original Trinity `~/RGB2msi/hyspex_mjolnir1024` paths. Additional script options can be passed after the subcommand, e.g. `--reference`, `--guide`, `--rgb-only`, `--rgb-nir`, `--output`. HSI color: R/G/B = 653.282/548.079/460.410 nm, SAM computed on 39 bands excluding directly observed 802.320 nm; show 548.079 and 933.823 nm single-band errors; 300×300 pixels at processed 0.1m sampling. The previous Figure 3 crop coordinates were not archived; the example reproduced crop and its metadata should be retained with the figure.

**PLSR bootstrap** `python manuscript_2026/run.py bootstrap --input /path/to/all_oof_predictions.csv` recomputes plot-cluster paired confidence intervals. It requires real test predictions with identical parent-plot/section IDs for both representations. It will fail on missing or mismatched IDs rather than silently pairing rows.

**Original reconstruction and guide preparation** `scripts/base/00_…` to `06_…` are retained source files, not modernized to work independently of the original Trinity filesystem. Running any of these requires the exact archived sensor files, 40-band Mjolnir encoder/decoder weights, and preparation outputs. Their historical defaults and original artifact names are retained.

## Updated scientific protocol (not supplied as executable rerun code)

- 148 labeled sections belonging to 50 parent plots.
- Outer evaluation: five GroupKFold splits by parent-plot ID; checkpoint selection within development-only plot groups.
- Supervised training-only normalization and target transformations; supervised seeds 42, 43 and 44; pooled outer out-of-fold evaluation.
- Independent unsupervised mapping for the **current field**, with frozen spectral encoder and decoder and no target labels used. The mapper remains **transductive** even when downstream supervised validation is plot-held-out.
- PLSR fitted within nested grouped development splits. PLSR results are not reseeded for each neural seed.
- Common-mask reconstruction comparison: 996,608 pixels across 40 bands, Gram RGB+802 vs Gram RGB-only vs tested CNMF vs bicubic. CNMF output normalized numerically from stored 8-bit scale.
- Low-res input simulated by Gaussian filtering (sigma=0.5) and eightfold downsampling; single 802.320nm high-resolution NIR guide derived from reference imagery, not third-camera measurement.

## Reproduction boundary

The exact *current* GroupKFold ResTrans21 training implementation, PLSR fitting script, CNMF run settings/script and the large original HDF5/prediction products are not present in this GitHub archive. They should be added from the completed Trinity rerun, with environment versions and file hashes, before the repository can claim full **end-to-end** reproduction. The present package reproduces selected analysis outputs and verifies archived result consistency; the old 20,000-epoch/section-stratified protocol is preserved for provenance only.

Do not run `legacy/scripts/07_restrans21_40band_5fold.py` for current manuscript results.
