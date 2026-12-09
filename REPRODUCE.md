# Reproducing the December 2026 Drones revised manuscript

The authoritative corrected analysis lives under **[manuscript_2026/](manuscript_2026/README.md)**. The untouched historical experiment scripts are under **[legacy/scripts/](legacy/scripts/)**.

## Reproduce current supervised evaluation (Trinity environment)

Prerequisites: original Sony/Mjolnir 40-band prepared HDF5, matched-section manifest and measured traits, RGB-only and RGB+802 reconstruction files, original ResTrans21 network source from `legacy/scripts/restrans_dual15/train_genuine_dual.py`, working `~/venvs/nerfstudio` and Slurm.

```bash
cd ~/HSI-SR/manuscript_2026/clean_rerun
# Optional: BASE, REPO, OUT environment overrides.
bash submit_clean.sh
```

`preflight.py` asserts 148 sections / 50 plots, checks nonoverlapping outer/inner group splits and data shapes, verifies the 802 nm band is reference-derived, hashes key inputs, and aborts before GPU jobs on failure. `gpu_fold.slurm` submits 15 jobs (3 seeds × 5 folds, up to 5 GPUs), each running `review_validation.py`. `plsr.slurm` runs `review_plsr_audited.py`; `summary.slurm` runs `aggregate_seeds.py`, which writes pooled OOF, neural seed metrics and paired plot-cluster bootstrap. The 20,000-epoch per-epoch Adam reset pertains only to the **historical** supervised workflow; this corrected rerun retains Adam state and uses inner-selection early stopping.

The original *unsupervised* 40-band reconstruction remains field-specific and is not refitted by the clean supervised rerun. See `manuscript_2026/scripts/base/` for its original preparation and reconstruction implementation, plus `manuscript_2026/clean_rerun/audit_drones_completed.py` for comparison audits.

## Figure 3 and archived numerical summaries

```bash
python manuscript_2026/run.py verify
python manuscript_2026/run.py figure3 --crop 300 300 300 300
python manuscript_2026/run.py bootstrap --input ~/DronesCleanRerun2026/seed42/all_oof_predictions.csv
```

The separate Figure 3 script reads the saved original reconstructions and verifies native Mjolnir channel selection; it does **not** retrain the mapper. Numerical `manuscript_2026/results/*.csv` are archived results from the manuscript; `verify` checks consistency, not that fresh training occurred.

## CNMF and bicubic

`manuscript_2026/cnmf_baseline/prepare_cnmf.py` and `evaluate_cnmf.py` are available; the specific external CNMF optimizer used to produce the archived output is not included. Original bicubic and diagnostics scripts are provided under `manuscript_2026/additional_revision_utilities/`.

## Historical experiments

The scripts in `legacy/scripts/` are kept byte-for-byte as an archival record. **Do not use the old fertilizer-stratified section-level folds to reproduce the current manuscript's plot-grouped validation.** Results in the repository root `results/` likewise describe the older experiment.
