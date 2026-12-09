# Registration-Free Sony–Mjolnir HSI reconstruction for wheat phenotyping

Repository for the manuscript **Registration-Free Fusion of Independently Acquired UAV RGB and Hyperspectral Imagery for Field-Scale Wheat Phenotyping** (Drones manuscript `drones-4759183`).

## Where to start

- **[manuscript_2026/](manuscript_2026/README.md)** — corrected December 2026 reviewer-revision analysis, scripts, PLSR, multi-seed GroupKFold ResTrans21 rerun, numerical summaries, Figure 3 and baseline utilities.
- **[manuscript_2026/clean_rerun/](manuscript_2026/clean_rerun/README_GITHUB.md)** — complete available Trinity Slurm source for 15 GPU tasks (3 seeds × 5 outer parent-plot folds), input auditing, nested supervised evaluation, PLSR and postflight result aggregation.
- **[legacy/scripts/](legacy/scripts/)** — all 24 original source files, retained for provenance, including original section-level, fertilizer-stratified supervised training.
- **[results/](results/)** — historical summary results; not the corrected December 2026 supervised metrics.
- **[reviewer_revision_2026/](reviewer_revision_2026/README.md)** — initial revision summaries and plotting/bootstrap script snapshots (retained for traceability).

## Revision commands on Trinity

```bash
git clone https://github.com/ZJiangsan/HSI-SR.git
cd HSI-SR
python manuscript_2026/run.py verify        # check archived revised summary values
python manuscript_2026/run.py figure3 --crop 300 300 300 300
cd manuscript_2026/clean_rerun
bash submit_clean.sh                        # requires original Trinity inputs and Slurm
```

**Scientific scope:** an unsupervised, acquisition-specific abundance-Gram mapper fits the single study field; it is not a pretrained cross-field calibration. The high-resolution 802.320-nm guide is extracted from the same Mjolnir HR reference used for evaluation; LR-HSI is synthesized by downsampling. The Sony RGB and Mjolnir imagery were independently acquired, without dense inter-sensor registration. Parent-plot-held-out prediction reduces supervised evaluation leakage but does **not** demonstrate unseen-field generalization of the transductive mapper.

**Reproducibility boundary:** The recovered clean-rerun and PLSR *source code* is now included. Large original source images, HDF5 cubes, neural checkpoints, and saved out-of-fold predictions still must be supplied from Trinity. The exact third-party optimizer source and tuning used for the tested CNMF output was not in the available archives; we provide preparation/evaluation tools. Repository documentation should therefore not be read as a verified one-command rerun of every manuscript table on a new computer.
