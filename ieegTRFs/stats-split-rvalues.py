# -*- coding: utf-8 -*-
"""
Created on Tue Jul 15 10:02:43 2025

Statistics on the split models - t-value only

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import mne
import sys

from joblib import Parallel, delayed
from ieegTRFs.config import *
from ieegTRFs.ieeg import *
from ieegTRFs.stats import rvals_split_against_random

# progress bar
import tqdm
from tqdm_joblib import tqdm_joblib

# %% settings
bands = ['nelson-gamma', 'delta', 'theta'] #['delta', 'theta', 'gamma']
band_dict = {bnd: arr for bnd, arr in zip(bands, np.array_split(range(0,30),3))}

band_idx = int(sys.argv[1])
for bnd,ix in band_dict.items():
    if band_idx in ix:
        band = bnd
        part = list(ix).index(band_idx)

mode = None
take = None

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

# collect the results here
all_band_results = []

# load the csv of the t-values from the main analysis - this csv gives info
# about the relevant features per parcel
df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')

# load the R2-values - this csv gives info about the relevant subjects
rvals_fname = f'{RES_PATH}/{band}-rvals-{str(mode)}{"-" + take if take else ""}-R2.csv'
df_rvals = pd.read_csv(rvals_fname)

# generate (parcel, model) tasks
band_tasks = []
for parcel in df_rtvals['label'].unique():
    if parcel == '???-lh':
        continue
    parcel_vals = df_rtvals[df_rtvals['label'] == parcel]
    
    # identify features
    # not: t-value is negative AND p-value is smaller than 0.05
    fts = parcel_vals.loc[~((parcel_vals['tvalue'] < 0) & (parcel_vals['pvalue'] <= 0.05)), 'feature'].values
    for model, mfts in SPLIT_MAP.items():
        if len(mfts) == len(fts) and sorted(mfts) == sorted(fts):
            band_tasks.append((parcel, model))
            
band_tasks = np.array_split(band_tasks, 10)[part]
 
print(f"\nProcessing band: {band}")

for parcel, model in band_tasks:
    print(f'{parcel}, {model}')

    # discard the features that have significantly negative R2 values
    parcel_vals = df_rtvals[df_rtvals['label'] == parcel]
    parcel_rvals = df_rvals[df_rvals['label'] == parcel]
    
    # extract subjects
    subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
    lbl = next(lbl for lbl in labels if lbl.name == parcel)

    # load these R-values (for these subjects and localize them
    all_rvals = []
    all_randvals = []

    # extract the R-values for the parcel
    results = Parallel(n_jobs=-1, prefer='threads')(delayed(extract_label_rvals)(
        subject, band, model, lbl,
        surface_infos[subject], source_spaces[subject], transes[subject],
        morphs[subject], src_to, mode, take, is_random=False
    ) for subject in subs)

    all_rvals.extend([r for r in results if r is not None])
    
    for subject in subs:
        rand_res = extract_label_rvals(subject, band, model, lbl,
                                       surface_infos[subject], source_spaces[subject], transes[subject],
                                       morphs[subject], src_to, mode, take, is_random=True)
        
        all_randvals.append(rand_res)
        
    # do the t-tests on the random outcomes in parallel
    testresults = Parallel(n_jobs=12, prefer='threads')(delayed(rvals_split_against_random)(
        results, all_randvals, randi, band, parcel, model, subs) for randi in range(1000))
    
    all_band_results.append(testresults) 

# store the stats for this band
df_band = pd.DataFrame(all_band_results)
df_band.to_csv(f'{RES_PATH}/{band}-split-tvals-{part}.csv', index=False)

pbar.close()