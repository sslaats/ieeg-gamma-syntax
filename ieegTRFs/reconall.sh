#!/bin/sh
#SBATCH --job-name=recon-all
#SBATCH --time=12:00:00
#SBATCH --partition=shared-cpu
#SBATCH --output=/YOUR/DIRECTORY/worker-logs/%x.%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB

module load Anaconda3
source activate mne
module load FreeSurfer/7.3.2-centos7_x86_64

SUBJECT=$(python ./get_participant.py $SLURM_ARRAY_TASK_ID)
INFILE="${SUBJECT}/ses-mri3t/anat/${SUBJECT}_ses-mri3t_run-1_T1w.nii.gz"

cd /YOUR/DIRECTORY/TO/DATA/ds003688/
export SUBJECTS_DIR=/YOUR/DIRECTORY/TO/DATA/ds003688//ds003688/derivatives/freesurfer/subjects

recon-all -subject $SUBJECT -i $INFILE -cw256 -all