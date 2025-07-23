# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 17:14:19 2025

@author: slaats
"""
# visualizing electrode placement

import os
import numpy as np
import pandas as pd
import mne
import pickle
import scipy
import ast

from joblib import Parallel, delayed
from ieegTRFs.config import *
from ieegTRFs.ieeg import *
from ieegTRFs.stats import rvals_split_against_random
from ieegTRFs.utils import lag_span

import nibabel as nib

# %% load the surface info and trans
SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False) for subject in SUBJECTS}


# create a source space for fsaverage (this takes a while)
if os.path.isfile(f'{subjects_dir}/fsaverage/ico6-src.fif'):
    src_to = mne.read_source_spaces(f'{subjects_dir}/fsaverage/ico6-src.fif')
else:

    src_to = mne.setup_source_space('fsaverage', 
                                    subjects_dir=subjects_dir)
    src_to.save(f'{subjects_dir}/fsaverage/ico6-src.fif')

 # compute source maps for all subjects
morphs = {
     subject: mne.compute_source_morph(
         src=source_spaces[subject],
         subject_from=subject,
         subject_to='fsaverage',
         src_to=src_to,
         subjects_dir=subjects_dir,
         verbose=False
     )
     for subject in SUBJECTS
 }

# %% 
subject = 'sub-03'
subject_brain = nib.load(f'{subjects_dir}/{subject}/mri/brain.mgz')
template_brain = nib.load(f'{subjects_dir}/fsaverage/mri/brain.mgz')

zooms = dict(translation=10, rigid=10, affine=10, sdr=5)
reg_affine, sdr_morph = mne.transforms.compute_volume_registration(
    subject_brain, template_brain, zooms=zooms, verbose=True)
subject_brain_sdr = mne.transforms.apply_volume_registration(
    subject_brain, template_brain, reg_affine, sdr_morph)

# %%


# %%
subject_electrode_coords = []

for subject in SUBJECTS:
    if subject == 'sub-09':
        continue
    
    ecog_chs = [ch for ch in surface_infos[subject]['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH]
    pos = np.array([ch['loc'][:3] for ch in ecog_chs])

    # Convert to MNI using subject's MRI
    mri_head_t = mne.transforms.invert_transform(transes[subject])    
    pos_mri = mne.transforms.apply_trans(mri_head_t['trans'], pos)
    pos_mni = mne.head_to_mni(pos_mri, subject=subject, mri_head_t=mri_head_t, subjects_dir=subjects_dir)
    subject_electrode_coords.append(pos_mni)

all_coords = np.vstack(subject_electrode_coords)

brain = mne.viz.Brain(
    "fsaverage",
    "lh",
    "pial",
    subjects_dir=subjects_dir,
    cortex="low_contrast",
    alpha=0.25,
    background="white",
    views=['lateral', 'medial'],
    size=(800, 1600),
    title='all-electrodes',
    silhouette=True
)

brain.add_foci(all_coords, hemi='lh', color='yellow',scale_factor=0.3)
brain.show_view(row=1,elevation=130)
img = brain.screenshot()

fig,ax=plt.subplots(figsize=(3,4))
ax.imshow(img)
ax.set_axis_off()
ax.set_title('Electrode locations')
plt.tight_layout()
fig.savefig(f'{FIG_PATH}/electrode-locs.svg')

#%%

# add them all to one info structure
ch_names = [f'ECoG{i}' for i in range(len(all_coords))]
info = mne.create_info(ch_names=ch_names, sfreq=128.0, ch_types='ecog')
montage = mne.channels.make_dig_montage(ch_pos=dict(zip(ch_names, all_coords)),
                                        coord_frame='mni_tal')

info.set_montage(montage)

# %% combine all

brain = mne.viz.Brain(
    "fsaverage",
    "lh",
    "pial",
    subjects_dir=subjects_dir,
    cortex="bone",
    background="white",
    views=['lateral', 'medial'],
    size=(800, 1600),
    title='all-electrodes',
    silhouette=True
)

for subject, info in surface_infos.items():
    brain.add_sensors(info, transes[subject], ecog=True, sensor_colors='red')
    
# %%
brain = mne.viz.Brain(
    "fsaverage",
    "lh",
    "pial",
    subjects_dir=subjects_dir,
    cortex="bone",
    background="white",
    views=['lateral', 'medial'],
    size=(800, 1600),
    title='all-electrodes',
    silhouette=True
)

for subj in SUBJECTS:
    if subj == 'sub-09':
        continue
    
    # Load the info structure for this subject (ECoG sensor locations)
    info = surface_infos[subj]
    
    # Load the trans file for this subject
    trans = transes[subj]
    morph = morphs[subj]
    
    # Extract ECoG channel positions in head coordinates
    ch_pos_head = {ch['ch_name']: ch['loc'][:3] for ch in info['chs']
                   if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH and ch['loc'].any()}
    
    coords_fsaverage = []
    for ch_name, head_coord in ch_pos_head.items():
        # Head -> MRI
        mri_coord = mne.transforms.apply_trans(trans['trans'], head_coord)
        # Morph MRI coord to fsaverage MRI coord
        fs_coord = morph.apply([mri_coord])[0]
        coords_fsaverage.append((ch_name, fs_coord))
        
        

    # Add foci for this subject's electrodes on fsaverage brain
    for ch_name, coord in coords_fsaverage:
        brain.add_foci(coord, scale_factor=0.5, color='red', hemi='both', name=f'{subj}_{ch_name}')

brain.show()

#%%
    # Morph subject info montage to fsaverage
    # Create DigMontage from info
    montage = mne.channels.make_dig_montage(ch_pos={ch['ch_name']: ch['loc'][:3] for ch in info['chs'] if ch['kind'] == mne.io.constants.FIFF.FIFFV_ECOG_CH})
    
    # Morph montage coordinates to fsaverage
    morph = mne.channels.morph_dig_montage(montage, subject_from=subj, subject_to='fsaverage', subjects_dir='subjects_dir')
    
    # Add sensors to brain visualization
    for ch_name, coord in morph.get_positions()['dig_ch_pos'].items():
        brain.add_foci(coord, scale_factor=0.5, color='red', hemi='both', name=f'{subj}_{ch_name}')

brain.show()


    