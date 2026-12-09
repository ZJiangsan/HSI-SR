# Clean reviewer revision rerun — Trinity
Archived from the completed `Drones_Clean_Rerun_2026.zip` source bundle.
Only the historical architecture-loader path was updated to reflect the
GitHub reorganization (`legacy/scripts/restrans_dual15`).

The 15 Slurm GPU jobs run three seeds (42, 43, 44) × five parent-plot
GroupKFold outer folds, with inner development-only selection, persistent
Adam optimization state and training-only scaling. `review_plsr_audited.py`
fits PLSR; `aggregate_seeds.py` audits paired OOF records and calculates
per-seed plot-cluster bootstrap confidence intervals.

Run on Trinity:
    cd ~/HSI-SR/manuscript_2026/clean_rerun
    bash submit_clean.sh

Requires original project HDF5 files, model weights, Python requirements,
Slurm, and the historical neural architecture in `legacy/scripts`.
Outputs to ~/DronesCleanRerun2026 by default. Input audit runs first.

The original unsupervised field mapper is not reoptimized here; it remains
the previously trained transductive reconstruction.
