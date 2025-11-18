#!/bin/sh
#SBATCH --job-name=bem-models
#SBATCH --time=9:00:00
#SBATCH --partition=shared-cpu
#SBATCH --output=/home/users/s/slaats/worker-logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16GB

module load Anaconda3
module load FreeSurfer/7.3.2-centos7_x86_64

source activate mne

cd /home/users/s/slaats/Documents/code/ieeg-gamma-syntax/

python ./watershed-bem.py $SLURM_ARRAY_TASK_ID


