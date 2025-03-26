# -*- coding: utf-8 -*-
"""
Created on Fri Oct 18 16:21:17 2024

@author: slaats
"""
# coregistration
import numpy as np
import nibabel as nib

# run watershed bem
mne.bem.make_watershed_bem(subject, bids_root)


T1 = nib.load('C:/Users/slaats/Documents/data/ds003688/sub-12/ses-mri3t/anat/sub-12_ses-mri3t_run-1_T1w.nii')

ras_vox_t = T1.header.get_ras2vox()
vox_mri_t = T1.header.get_vox2ras_tkr()
ras_mri_t = mne.transforms.combine_transforms(ras_vox_t, vox_mri_t)
montage.apply_trans(ras_mri_t)
