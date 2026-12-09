# HSI-SR: December 2026 revised Drones manuscript

**Current, manuscript-aligned workspace:** [manuscript_2026/](manuscript_2026/README.md)  
**Preserved historical code:** [legacy/scripts/](legacy/scripts/)  
**Original historical result files:** [results/](results/)  
**Initial revision numerical archive:** [reviewer_revision_2026/](reviewer_revision_2026/)

The paper evaluates case-specific, registration-free abundance-Gram 40-band reconstruction using independently acquired Sony RGB and HySpex Mjolnir field imagery, with a separate supervised wheat-trait evaluation.

## Which version to use?

The earlier `scripts/` directory contained the initial 2018-data training workflow: 20,000 epoch maximum, 5 fertilizer-stratified *section-level* folds, full-dataset scaling, and test/validation fold checkpoint selection. These scripts were moved unmodified to `legacy/scripts/` **and are not the corrected supervised manuscript protocol**.

`manuscript_2026/` contains all source files currently available for the December 2026 revision: unchanged reconstruction/preparation implementation copied from the historical workflow where still applicable, the newer Figure 3 and plot-bootstrap scripts, curated numerical summaries, a consistency validator, and one command-line entry point. It intentionally does **not** misrepresent historical supervised code as the corrected parent-plot-grouped training implementation. See the manifest/limitations there.

### Quick start

```bash
python manuscript_2026/run.py verify
python manuscript_2026/run.py figure3 --crop 300 300 300 300
python manuscript_2026/run.py bootstrap --input ~/DronesRevision2026/all_oof_predictions.csv
```

The latter commands require real saved HDF5 cubes and out-of-fold predictions on Trinity. The original field data, model weights, full 5-outer-fold × 3-seed corrected neural training script and large training outputs are **not bundled**; see [manuscript_2026/README.md](manuscript_2026/README.md).

The 802.320-nm guide is extracted from the high-resolution Mjolnir reference (not an independent NIR camera); LR-HSI is synthetically downsampled; the unsupervised mapper is transductive, fitted to the study field. Plot-held-out validation applies to the **supervised crop-trait models**, not unseen-field reconstruction.
