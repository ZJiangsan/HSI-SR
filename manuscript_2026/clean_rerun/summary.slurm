#!/bin/bash
#SBATCH --job-name=drones_clean_summary
#SBATCH --partition=defq
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=04:00:00
set -euo pipefail
source "$HOME/venvs/nerfstudio/bin/activate"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u "$CODE/aggregate_seeds.py" --root "$OUT" --code "$CODE"
