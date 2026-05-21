# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 10:30:23 2025

@author: slaats
"""
import mne
from ieegTRFs.config import *
#%%
for subject in SUBJECTS:

    # create a source space for the participant
    src = mne.setup_source_space(subject,  
                               subjects_dir=subjects_dir,
                               surface='pial')
    
    src.save(f'{subjects_dir}/{subject}/ico6-pial-src.fif')

# %% also create one for fsaverage
src_to = mne.setup_source_space('fsaverage', 
                                subjects_dir=subjects_dir)
src_to.save(f'{subjects_dir}/fsaverage/ico6-pial-src.fif')

#%%