#!/bin/bash
#SBATCH -p regular
#SBATCH -J conc
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 18
#SBATCH --mem=64G
#SBATCH -o /scratch/s4636708/aida/derived/logs/slurm/conc_%j.out
#
# Einasto fits and concentrations of the final sample's haloes (scripts/data/compute_concentration.py):
#   sbatch scripts/slurm/compute_concentration.sbatch

set -euo pipefail
source "$HOME/software/habrok_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd /home2/s4636708/master_thesis_project

python -u scripts/data/compute_concentration.py --ncpu "$SLURM_CPUS_PER_TASK"
