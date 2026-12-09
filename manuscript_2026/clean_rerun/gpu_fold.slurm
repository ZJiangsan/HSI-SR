#!/bin/bash
#SBATCH --job-name=drones_clean_nn
#SBATCH --partition=defq
#SBATCH --array=1-15%5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=12:00:00
set -euo pipefail
source "$HOME/venvs/nerfstudio/bin/activate"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
id=${SLURM_ARRAY_TASK_ID:?}
seed=$((42+(id-1)/5))
fold=$((1+(id-1)%5))
DEST="$OUT/seed${seed}/fold${fold}"
if [[ -e "$DEST" ]]; then echo "Refuse to overwrite $DEST" >&2; exit 2; fi
mkdir -p "$DEST"
python -u "$CODE/review_validation.py" --repo "$REPO" \
  --data-dir "$BASE/cross_sensor_functional_validation_sections" \
  --guide-h5 "$BASE/sony_cross_sensor/cross_sensor_hr_guide_1000x1000.h5" \
  --out "$DEST" --fold "$fold" --seed "$seed" \
  --epochs 600 --patience 45 --batch 16 --lr 5e-5
