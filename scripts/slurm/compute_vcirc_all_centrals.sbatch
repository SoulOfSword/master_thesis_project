#!/bin/bash
#SBATCH -p regular
#SBATCH -J vcirc_sph
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -o /scratch/s4636708/aida/derived/logs/slurm/vcirc_spherical_centrals_%j.out
#
# TEST ONLY (Santos-Santos et al. 2020 method; the main analysis is untouched): spherical circular-velocity
# diagnostics (scripts/data/compute_vcirc_spherical.py) of every z = 0 central with >= 1 star particle, CDM and
# vSIDM (the list below), into processed/vcirc_spherical_centrals, for scripts/plots/scaling/plot_eta_all_centrals.py:
#   sbatch /home2/s4636708/master_thesis_project/scripts/slurm/compute_vcirc_all_centrals.sbatch

set -euo pipefail
source "$HOME/software/habrok_env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PROJECT=/home2/s4636708/master_thesis_project
GALAXIES=/scratch/s4636708/aida/derived/tmp/eta_all_centrals_galaxies.txt
OUTDIR=/scratch/s4636708/aida/derived/processed/vcirc_spherical_centrals
cd "$PROJECT"

python -u scripts/data/compute_vcirc_spherical.py --galaxies "$GALAXIES" --outdir "$OUTDIR" --ncpu "$SLURM_CPUS_PER_TASK"
