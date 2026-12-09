# Drones 4759183 — corrected manuscript analysis and source

This directory merges the original, *still applicable* cross-sensor HSI reconstruction code with the actual December 2026 reviewer-revision supervised rerun scripts, plus spectral-baseline tooling and archived summary numbers.

## File layout

```text
manuscript_2026/
  clean_rerun/                    # 15 GPU jobs (5 GroupKFold × 3 seeds), PLSR, checks
    submit_clean.sh              # input audit + Slurm submission
    review_validation.py         # correct supervised ResTrans21 protocol
    review_plsr_audited.py        # nested GroupKFold PLSR
    preflight.py                 # audited source inputs and split IDs
    aggregate_seeds.py          # pooled OOF, 3-seed sensitivity and 10k bootstrap
  scripts/base/                 # unchanged original reconstruction source
  scripts/revision/             # visual Figure 3 and bootstrap script
  cnmf_baseline/                # CNMF preparation/evaluation, not its optimizer
  additional_revision_utilities/
  results/                      # published revision summary CSVs
  run.py                        # verify / figure3 / bootstrap / original source wrappers
  verify_manuscript_metrics.py # consistency check on archived CSVs
```

All 24 old scripts are preserved under `../legacy/scripts/`, including the original network architecture file imported by the corrected supervised rerun. The original results under `../results/` are historical.

## Quick verification

```bash
python manuscript_2026/run.py verify
python manuscript_2026/run.py figure3 --crop 300 300 300 300
python manuscript_2026/run.py bootstrap --input ~/DronesCleanRerun2026/seed42/all_oof_predictions.csv
```

Use the `bootstrap` option on real plot/section-aligned PLSR OOF predictions (not archived aggregate metrics). Each seed's OOF rows are checked independently.

## Execute the corrected supervised analysis

```bash
cd ~/HSI-SR/manuscript_2026/clean_rerun
bash submit_clean.sh
```

Prerequisites: files documented in `clean_rerun/README_GITHUB.md`, network source at `legacy/scripts/restrans_dual15/train_genuine_dual.py`, `~/venvs/nerfstudio`, access to Trinity Slurm. An input preflight runs before any GPU jobs. Output remains in `~/DronesCleanRerun2026` unless `OUT` is set.

## Data and scientific scope

- Source data: 148 labeled sections nested in 50 parent plots; 40 selected native Mjolnir bands; 802.320 nm guide derived from HR Mjolnir reference.
- Reconstruction: one unsupervised, transductive mapper fitted to the observed field; synthesized LR-HSI by Gaussian blur and ×8 downsampling; decoder/encoder pretrained and frozen for mapper fitting.
- Corrected downstream prediction: outer GroupKFold on parent-plot IDs, development-only inner checkpoint selection and training-only normalization, 3 neural seeds (42–44); PLSR uses nested grouped model selection.
- Baselines: common-mask RMSE/MAE/SAM for Gram RGB-only, Gram RGB+802, bicubic and tested CNMF; CNMF outputs normalized from their stored 8-bit representation.
- Figure 3 native bands: 653.282, 548.079, 460.410 nm color channels; 548.079 and 933.823 nm per-band image/error maps; SAM computed without the 802.320-nm anchor.

**Limits of this archive:** The actual corrected training *scripts* are included, but original input HDF5, source images, model weights, executed Slurm output logs and outer-OOF predictions are not included due to size/external data provenance. The original third-party CNMF solver and its exact tuning are still missing. Reproduction of every manuscript result requires those artifacts. Available scripts were syntax-checked during package consolidation; do not conflate that with a full HPC rerun performed inside GitHub.
