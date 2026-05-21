# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 12:15:48 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import nibabel as nib
import mne
import mne_bids

from ieegTRFs.config import *

# %% settings
bids_dir= DATA_PATH
subjects_dir = f'{DATA_PATH}/derivatives/freesurfer/subjects'
os.environ['SUBJECTS_DIR'] = subjects_dir

session = 'iemu'
datatype = 'ieeg'
task = 'film'
acquisition = 'clinical'

# %% create a source space for fsaverage (for the morph map)
# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

# %% per subject
for sub in SUBJECTS:
    
    subject = sub[-2:]

    # load epochs for the participant to obtain info structure
    fname = f'{DATA_PATH}/derivatives/preprocessed/sub-{subject}-delta-epochs.pkl'
    
    try:
        with open(fname, 'rb') as f:
            epochs = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: epochs delta band does not exist')
        continue
                
    info = epochs.info
    del epochs
    
    # electrodes info
    electrodes_path = mne_bids.BIDSPath(subject=subject,
                                        session=session,
                                        suffix='electrodes',
                                        extension='tsv',
                                        datatype=datatype,
                                        acquisition=acquisition,
                                        root=bids_dir)
    electrodes = pd.read_csv(str(electrodes_path), sep='\t', header=0, index_col=None)
    coords = electrodes[['x', 'y', 'z']].values
    
    channels_path = mne_bids.BIDSPath(subject=subject,
                                        session=session,
                                        suffix='channels',
                                        extension='tsv',
                                        datatype=datatype,
                                        task=task,
                                        acquisition=acquisition,
                                        root=bids_dir)
    channels = pd.read_csv(str(channels_path.match()[0]), sep='\t', header=0, index_col=None)
    
    # get the MRI
    x = nib.load(os.path.join(f'{subjects_dir}/sub-{subject}', 'mri', 'orig.mgz'))
        
    vox_coords = mne.transforms.apply_trans(np.linalg.inv(x.affine), coords)
    ras_coords = mne.transforms.apply_trans(x.header.get_vox2ras_tkr(), vox_coords)
    ras_coords = ras_coords / 1000
    
    montage = mne.channels.make_dig_montage(ch_pos=dict(zip(info.ch_names, ras_coords)), coord_frame='mri')
    info = info.set_montage(montage)
    
    # trans argument became mandatory
    identity_trans = mne.transforms.Transform('head', 'mri')
        
    # save the trans and the info for later
    # NB: the info file will always show 'delta' frequency range!
    mne.io.write_info(f'{DATA_PATH}/derivatives/preprocessed/sub-{subject}-surface-info.fif', info)
    mne.write_trans(f'{DATA_PATH}/derivatives/preprocessed/sub-{subject}-trans.fif', identity_trans, overwrite=False)
    
    # create a source space for the participant
    src = mne.setup_source_space(subject,  
                               subjects_dir=subjects_dir)
    src.save(f'{subjects_dir}/{subject}/ico6-src.fif')

#%% create a source space with more vertices
for sub in SUBJECTS:
    src = mne.setup_source_space(subject, spacing='ico8', surface='pial',
                               subjects_dir=subjects_dir)
    src.save(f'{subjects_dir}/{subject}/ico8-src.fif')

#%%
# also for fsaverage
fsav_src = mne.setup_source_space('fsaverage', spacing='all', surface='pial',
                                  subjects_dir=subjects_dir)
fsav_src.save(f'{subjects_dir}/{subject}/pial-src.fif')
    