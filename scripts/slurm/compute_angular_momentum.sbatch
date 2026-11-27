#!/bin/bash
#SBATCH -p regular
#SBATCH -J angmom
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -o /scratch/s4636708/aida/derived/logs/slurm/angmom_%j.out
#
# Cumulative angular-momentum moments of the stars and the neutral gas of the MORDOR discs
# (scripts/data/compute_angular_momentum.py), for the mock manifest:
#   sbatch scripts/slurm/compute_angular_momentum.sbatch
# or for a list of galaxies (one "model snap subID" per line):
#   GALAXIES=/path/to/list.txt sbatch --export=ALL scripts/slurm/compute_angular_momentum.sbatch
# Needs the gas_kinematics files of the same galaxies (compute_gas_kinematics.sbatch) first.

set -euo pipefail
source "$HOME/software/habrok_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd /home2/s4636708/master_thesis_project

python -u scripts/data/compute_angular_momentum.py ${GALAXIES:+--galaxies "$GALAXIES"} --ncpu "$SLURM_CPUS_PER_TASK"
