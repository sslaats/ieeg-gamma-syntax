# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 11:01:17 2025

@author: slaats
"""
import matplotlib.pyplot as plt
import seaborn as sns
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

# progress bar
import tqdm
from tqdm_joblib import tqdm_joblib

# %% settings
bands = ['delta', 'theta', 'gamma']
modes = [None, 'pca_flip', 'mean', 'mean_flip']
take = None

lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# %% load the surface info and trans
SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 
transes = {subject: mne.read_trans(f'{DATA_PATH}/derivatives/preprocessed/{subject}-trans.fif') for subject in SUBJECTS}
source_spaces = {subject: mne.read_source_spaces(f'{subjects_dir}/{subject}/ico6-src.fif', verbose=False) for subject in SUBJECTS}

# load the labels
labels = mne.read_labels_from_annot('fsaverage',
                                    parc='HCPMMP1',
                                    hemi='lh',
                                    subjects_dir=subjects_dir,
                                    verbose=False)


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


lags = lag_span(tmin=-0.1, tmax=1.0, sfreq=128)
times = lags/128

# %%
band = 'delta'
model = 'split_distributional_topdown_surprisal_bottomup'
parcel = 'L_A5_ROI-lh'

# TEMPORARY
# load the R2-values - this csv gives info about the relevant subjects
df_band = pd.read_csv(f'{RES_PATH}/{band}-split-tvals.csv')
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-None-R2.csv')

# TEMPORARY
parcel_rvals = df_rvals[df_rvals['label'] == parcel]
subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()

# get the split features present in the model
split_fts = FEATURES_SPLIT[model][-2:]
        
lbl = next(lbl for lbl in labels if lbl.name == parcel)

# extract parcel data
# !!!!! change parcel back to label
parcel_data = df_band.loc[df_band['label'] == parcel]
 
# fit all modes
none = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
    subject, band, model, lbl, surface_infos[subject],
    source_spaces[subject], transes[subject], morphs[subject],
    src_to, None, take, split_fts, tmin=-0.1, is_random=False)
    for subject in subs)

pcaflip = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
    subject, band, model, lbl, surface_infos[subject],
    source_spaces[subject], transes[subject], morphs[subject],
    src_to, 'pca_flip', take, split_fts, tmin=-0.1, is_random=False)
    for subject in subs)

meanflip = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
    subject, band, model, lbl, surface_infos[subject],
    source_spaces[subject], transes[subject], morphs[subject],
    src_to, 'mean_flip', take, split_fts, tmin=-0.1, is_random=False)
    for subject in subs)

mean = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_trf)(
    subject, band, model, lbl, surface_infos[subject],
    source_spaces[subject], transes[subject], morphs[subject],
    src_to, 'mean', take, split_fts, tmin=-0.1, is_random=False)
    for subject in subs)

# %% let's visualize all of them
fig,axes = plt.subplots(nrows=4, sharex=True,sharey=True,figsize=(5,9))

for ax, mode, trfs in zip(axes, modes, [none, pcaflip, mean, meanflip]):
    
    lowlist = np.array([trf['bottomup_low_surprisal'] for trf in trfs])
    highlist = np.array([trf['bottomup_high_surprisal'] for trf in trfs])
    
    ax.plot(times, np.mean(lowlist,axis=0), color='cornflowerblue')
    ax.fill_between(times, np.mean(lowlist,axis=0)-np.std(lowlist,axis=0),
                    np.mean(lowlist,axis=0)+np.std(lowlist,axis=0),
                    color='cornflowerblue', alpha=0.5)
    
    ax.plot(times, np.mean(highlist,axis=0), color='orangered')
    ax.fill_between(x=times,
                    y1=np.mean(highlist,axis=0)-np.std(highlist,axis=0),
                    y2=np.mean(highlist,axis=0)+np.std(highlist,axis=0),
                    color='orangered', alpha=0.5)

    ax.set_title(str(mode))
    
