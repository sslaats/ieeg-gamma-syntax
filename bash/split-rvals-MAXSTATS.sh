#!/bin/sh
#SBATCH --job-name=split-stats
#SBATCH --time=3:00:00
#SBATCH --partition=shared-cpu
#SBATCH --output=/home/users/s/slaats/worker-logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10GB

module load Anaconda3
source activate mne

cd /home/users/s/slaats/Documents/code/ieeg-gamma-syntax/

python ./stats-split-rvalues-MAXSTATS.py
