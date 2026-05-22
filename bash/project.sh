#!/bin/sh
#SBATCH --job-name=affine-registration
#SBATCH --time=3:00:00
#SBATCH --partition=shared-cpu
#SBATCH --output=/home/users/s/slaats/worker-logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10GB

module load Anaconda3
source activate mne

cd /home/users/s/slaats/Documents/code/ieeg-gamma-syntax/

python ./project.py $SLURM_ARRAY_TASK_ID


