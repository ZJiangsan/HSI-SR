#!/bin/bash
#SBATCH --job-name=drones_clean_spec
#SBATCH --partition=defq
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=06:00:00
set -euo pipefail
source "$HOME/venvs/nerfstudio/bin/activate"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u "$CODE/audit_drones_completed.py" --root "$OUT" --base "$BASE" --out "$OUT/spectral_audit"
