#!/bin/bash
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%A_%a.out
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export NUMBA_CACHE_DIR=/tmp/numba_$USER PYTHONUNBUFFERED=1
echo "host $(hostname) start $(date) args $*"
"${R1_PYTHON:-python3}" "$@"
echo "exit $? end $(date)"
