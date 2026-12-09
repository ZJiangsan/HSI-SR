#!/bin/bash
set -euo pipefail
CODE="$(cd "$(dirname "$0")" && pwd)"
BASE="${BASE:-$HOME/RGB2msi/hyspex_mjolnir1024}"
REPO="${REPO:-$HOME/HSI-SR}"
OUT="${OUT:-$HOME/DronesCleanRerun2026}"
export CODE BASE REPO OUT
source "$HOME/venvs/nerfstudio/bin/activate"
mkdir -p "$OUT/logs"
[[ ! -e "$OUT/job_ids.txt" ]] || { echo "Previous clean submission found: $OUT/job_ids.txt. Refusing duplicate submission." >&2; exit 1; }
python "$CODE/preflight.py" --base "$BASE" --repo "$REPO" --out "$OUT"
# Avoid inherited SBATCH_EXPORT from earlier sessions.
unset SBATCH_EXPORT || true
common="ALL,CODE=$CODE,BASE=$BASE,REPO=$REPO,OUT=$OUT"
gpu=$(sbatch --parsable --export="$common" --output="$OUT/logs/nn_%A_%a.log" "$CODE/gpu_fold.slurm")
plsr=$(sbatch --parsable --export="$common" --output="$OUT/logs/plsr_%j.log" "$CODE/plsr.slurm")
spectral=$(sbatch --parsable --export="$common" --output="$OUT/logs/spectral_%j.log" "$CODE/spectral.slurm")
summary=$(sbatch --parsable --export="$common" --dependency="afterok:$gpu:$plsr" --output="$OUT/logs/summary_%j.log" "$CODE/summary.slurm")
cat > "$OUT/job_ids.txt" <<EOF
GPU multi-seed five-fold (15 tasks, max 5 concurrent): $gpu
Audited PLSR: $plsr
Same-mask spectral baseline: $spectral
Postflight statistical summary (after GPUs + PLSR): $summary
EOF
cat "$OUT/job_ids.txt"
echo "All results isolated in $OUT; old models and outputs unchanged."
