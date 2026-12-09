# Reproduction guide (December 2026 manuscript)

Use the maintained workspace at [manuscript_2026](manuscript_2026/README.md). The historical workflow is archived at [legacy/scripts](legacy/scripts/).

## Auditable now

```bash
python manuscript_2026/run.py verify       # audit stored numerical summaries
python manuscript_2026/run.py figure3 --crop 300 300 300 300
python manuscript_2026/run.py bootstrap --input ~/DronesRevision2026/all_oof_predictions.csv
```

All CSVs under `manuscript_2026/results/` are **transcriptions of completed revision results**, not newly computed from raw images. The Figure 3 script reconstructs the composite and SAM / single-band error maps from saved HDF5 cubes (it does not fit the mapper). Bootstrap can recompute PLSR plot-clustered contrasts from **actual paired, plot/section-aligned OOF predictions** only.

## Full end-to-end reconstruction and supervised training

`manuscript_2026/scripts/base/` retains the reconstruction sources that continue to apply (pretraining, Sony guide preparation, original RGB-only and RGB+802 abundance-Gram implementations, RGB resolution ablation, matched-section preparation). These scripts still contain original Trinity absolute-path assumptions and require source imagery, masks and pretrained weights. Consult source comments and change paths before running.

**Not bundled yet:** the exact completed clean rerun code for nested five-outer-parent-plot GroupKFold supervised ResTrans21 (three seeds, development-only selection and scaling), associated PLSR fitting code, output predictions, and CNMF baseline implementation. Those files must be exported from the Trinity revision directories before claiming the repository alone can regenerate the complete revised paper. Historical `legacy/scripts/restrans_dual15/` and `legacy/scripts/nir802_prediction/` are NOT substitutes.

The original repository's `results/` directory represents historical rather than corrected validation, so do not use its `results/functional_validation/*` files as revised manuscript results.
