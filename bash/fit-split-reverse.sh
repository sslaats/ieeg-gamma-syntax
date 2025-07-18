#!/bin/sh
#SBATCH --job-name=trf-split-reverse
#SBATCH --time=24:00:00
#SBATCH --partition=public-cpu
#SBATCH --output=/home/users/s/slaats/worker-logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB

module load Anaconda3
source activate mne

cd /home/users/s/slaats/Documents/code/ieeg-gamma-syntax/

python ./fit-split-reverse.py $SLURM_ARRAY_TASK_ID


