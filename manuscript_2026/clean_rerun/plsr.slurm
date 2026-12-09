#!/bin/bash
#SBATCH --job-name=drones_clean_plsr
#SBATCH --partition=defq
#SBATCH --cpus-per-task=8
#SBATCH --mem=45G
#SBATCH --time=06:00:00
set -euo pipefail
source "$HOME/venvs/nerfstudio/bin/activate"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u "$CODE/review_plsr_audited.py" --repo "$REPO" \
  --data-dir "$BASE/cross_sensor_functional_validation_sections" \
  --guide-h5 "$BASE/sony_cross_sensor/cross_sensor_hr_guide_1000x1000.h5" \
  --out "$OUT/plsr"
