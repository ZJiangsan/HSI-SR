# Drones 2026: clean, audited rerun (Trinity)

## Intent
- **Reruns all downstream models**: five outer plot-held-out folds of ResTrans21 for each of **three seeds** (42, 43, 44), five learned inputs and two frozen genuine-HSI transfers per fold. 15 Slurm GPU array tasks, **at most 5 running simultaneously**.
- **Reruns PLSR baselines** on the same outer plots, with inner plot-group selection of components, and without the invalid Sony DN/NIR reflectance 'NDVI' ratio. These models use section band means+SD and are not spatial CNN models.
- **Rechecks reconstruction comparisons**, including bicubic, RGB-only and RGB+802, using first 1000×1000 pixels, and separately reported all/valid/plot-and-valid masks.
- **Rebuilds paired bootstrap** from matching OOF observations with full parent-plot resampling (10,000 resamples). Neural seed repetitions are **NOT** pooled as independent test cases.
- **Does not refit the original RGB→HSI or RGB+802→HSI mapper** or pretrained HSI encoder/decoder; it checks frozen original reconstructions. Existing exploratory mapper refits are not used.
- **Does not run CNMF** (already being run separately) or claim actual misalignment without source orthomosaics and verified landmarks.
- Creates new results under `~/DronesCleanRerun2026`, leaves `~/DronesRevision2026` and existing pretrained models untouched.

## Launch
Transfer ZIP to Trinity home, then:

```bash
unzip -q Drones_Clean_Rerun_2026.zip
cd Drones_Clean_Rerun_2026
bash submit_clean.sh
```

Runs an input audit **before submitting anything**. If preflight fails, no GPU jobs are submitted. It verifies input dimensions, completeness, 50 plot IDs, lack of group-overlap, reference-derived NIR guide correlation, and stores SHA256 hashes of key source and input files.

Logs: `~/DronesCleanRerun2026/logs/`. Job IDs: `~/DronesCleanRerun2026/job_ids.txt`.

```bash
squeue -u "$USER"
cat ~/DronesCleanRerun2026/job_ids.txt
```

## Principal outputs
- `preflight.json`, `preflight_splits.csv`, `input_sha256.json`
- `seed{42,43,44}/fold{1..5}/outer_oof.csv`, `split_audit.csv`, histories, checkpoints
- `plsr/plsr_oof.csv`, `plsr/plsr_inner_selection.csv`
- `spectral_audit/spectral_mask_comparison.csv`, `audit_checks.csv`
- `seed{42,43,44}/pooled_oof_metrics.csv`, `paired_plsr_bootstrap.csv`
- `neural_seed_sensitivity.csv`, `POSTFLIGHT_PASS.txt`

## Methodology limitations to report
- GroupKFold is **not fertilizer-stratified**; the inner fold uses GroupShuffleSplit. No parent plots overlap between training, inner validation, or outer test.
- Neural model is fitted only on the inner training set; checkpoint selected on inner validation and **not refit** with the inner validation afterwards. PLSR selects on inner validation and **refits** on the 40 outer training plots. Methods should make this comparison limitation clear.
- The frozen mapping is **transductive** because its unsupervised training used the field, including downstream held-out plots. Plot held-out prediction does not establish unseen-field reconstruction generalization.
- The existing HSI reference RGB+802 guide contains an **HR Mjolnir reference-derived 802 nm band**. No independent HR-NIR sensor is implied.
- Spectral metric definitions and masks must match any displayed manuscript table; `spectral_mask_comparison.csv` provides common RMSE/MAE/SAM but not PSNR/ERGAS.
- Different neural seeds do not represent independent observed plot datasets; report descriptive seed variability and within-seed clustered bootstrap separately.

## Version control note
This archive captures the tested revision scripts for reproducible *rerun* on Trinity. It cannot itself validate Trinity data bytes or final GPU execution. Verify `POSTFLIGHT_PASS.txt` plus Slurm exit codes before updating manuscript. Any failed job should be investigated rather than inferred complete from the web dashboard.
