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

# %% settings
bids_dir='C:/Users/slaats/Documents/data/ds003688'
subjects_dir = 'C:/Users/slaats/Documents/data/ds003688/derivatives/freesurfer/subjects'

session = 'iemu'
datatype = 'ieeg'
task = 'film'
acquisition = 'clinical'

resultsdir = 'C:/Users/slaats/Documents/analysis/ieeg-gamma-syntax/results/'
band = 'delta'
model = 'main_null'

participants = pd.read_csv('C:/Users/slaats/Documents/data/ds003688/participants.tsv', sep='\t')
age_req = 18
hand = 'R'
hemi = 'L'
lang_dom = 'L'

# note: subject 9 task is run 2
suitable = participants.loc[(participants['age']>=age_req) &
                            (participants['handedness']==hand) &
                            (participants['iEEG_hemisphere']=='L') &
                            (participants['language_dominance']=='L')]

os.environ['SUBJECTS_DIR'] = subjects_dir

# %%
for sub in suitable.participant_id:
    
    subject = sub[-2:]

    # load the TRF for the participant to obtain info structure
    fname = f'{resultsdir}/sub-{subject}/sub-{subject}-{band}-{model}-TRF.pkl'
    
    try:
        with open(fname, 'rb') as f:
            TRF_model = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: {model} in {band} band does not exist')
        continue
                
    info = TRF_model.info
    del TRF_model
    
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
    
    #
    x = nib.load(os.path.join(f'{subjects_dir}/sub-{subject}', 'mri', 'orig.mgz'))
    vox_coords = np.round(mne.transforms.apply_trans(np.linalg.inv(x.affine), coords)).astype(int)
    ras_coords = mne.transforms.apply_trans(x.header.get_vox2ras_tkr(), vox_coords)
    ras_coords = ras_coords / 1000
    
    montage = mne.channels.make_dig_montage(ch_pos=dict(zip(info.ch_names, ras_coords)), coord_frame='mri')
    info = info.set_montage(montage)
    
    # trans argument became mandatory
    identity_trans = mne.transforms.Transform('head', 'mri')
    fig = mne.viz.plot_alignment(info, trans=identity_trans,
               subject='sub-' + subject,
               subjects_dir=subjects_dir,
               surfaces=['pial'],
               coord_frame='mri')
    mne.viz.set_3d_view(fig, 180, 70, distance=.5)
    
    xy, im = mne.viz.snapshot_brain_montage(fig, info)
    
    # save the figure
    #im.savefig(f'{resultsdir}/sub-{subject}/sub-{subject}-electrodes.svg')
    
    # save the trans and the info for later
    # NB: the info file will always show 'delta' frequency range!
    mne.io.write_info(f'{resultsdir}/sub-{subject}/sub-{subject}-surface-info.fif', info)
    mne.write_trans(f'{resultsdir}/sub-{subject}/sub-{subject}-trans.fif', identity_trans)

#%% let's try to set up a source space

