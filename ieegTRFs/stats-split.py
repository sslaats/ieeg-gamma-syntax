# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 10:50:42 2025

Statistics on the split models.

Flow of the script:
    - Load csv that contains info about which features *do not negatively* contribute
        in each parcel
    - Per parcel,
        - Examine contribution of split against null models
        - If positive:
            -  Examine splits for all features in TRFs
            - (For reference: examine split of null models)
        - Visualize together

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.stats import lmer_permutation_test
import mne

# %% settings
bands = ['delta', 'theta', 'gamma']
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

# %% analysis per parcel
for band in bands:
    
    # load the csv
    df_rtvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-tvalues-{str(mode)}-R2.csv')
    
    # load the rvalues
    if take == None:
        df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-R2.csv')
    else:
        df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-{str(mode)}-{take}-R2.csv')
    
    # loop over the parcels 
    for parcel in df_rtvals['label'].unique():
        
        if parcel == '???-lh':
            continue
        
        # discard the features that have significantly negative R2 values
        parcel_vals = df_rtvals.loc[df_rtvals['label'] == parcel]
        parcel_rvals = df_rvals.loc[df_rvals['label'] == parcel]
        
        # identify the features
        # not: t-value is negative AND p-value is smaller than 0.05
        fts = parcel_vals.loc[~((parcel_vals['tvalue'] < 0)&(parcel_vals['pvalue'] <= 0.05)), 'feature'].values
        
        models = []
        
        # choose the right models
        # if all features are relevant, we have 4 potential splits
        for model, mfts in SPLIT_MAP.items():
            
            if len(mfts) != len(fts):
                continue
            
            elif fts.sort() == mfts.sort():
                models.append(model)
            
        # find which participants have sensors in that area
        subs = parcel_rvals.loc[~pd.isna(parcel_rvals['rvalue']), 'subject'].unique()
        
        # load these R-values and localize them
        for model in models:
            
            all_randvals = []
            all_rvals = []
                                    
            for subject in subs:
                
                surface_info = surface_infos[subject]
                src = source_spaces[subject]
                trans = transes[subject]
                
                rfname = f'{RES_PATH}/{subject}/{subject}-{band}-{model}-R2-R2.npy'
                
                try:
                    R_model = np.load(rfname)
                except FileNotFoundError:
                    print(f'{subject}: {model} in {band} band does not exist')
                    continue
        
                rvals = R_model.copy()
                           
                # turn the values into an evoked
                evokedvals = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                             tmin=0.0,
                                             info=surface_info)
                
                # now we turn it into a stc
                stc = mne.stc_near_sensors(evokedvals,
                                           trans,
                                           subject,
                                           subjects_dir=subjects_dir,
                                           src=src,
                                           verbose=False
                                           )
                
                # morph to fsaverage
                morph = mne.compute_source_morph(src=src,
                                                 subject_from=subject,
                                                 subject_to='fsaverage',
                                                 src_to=src_to,
                                                 subjects_dir=subjects_dir,
                                                 verbose=False)
                
                stc = morph.apply(stc)
                
                # get the label
                lbl = [lbl for lbl in labels if lbl.name == parcel][0]
                               
                # extract label R-value
                ltc = mne.extract_label_time_course(stc, lbl, src=src_to,
                                                    mode=mode,
                                                    allow_empty=True,
                                                    verbose=False)
                                
                if mode == None:
                    
                    # remove all zero-values (this means there was no sensor close
                    # to these vertices) and turn them into np.nan
                    maxvals = []
                    for lt in ltc:
                       
                        nozero = lt.copy()[lt != 0]
                        if len(nozero) == 0:
                            maxvals.append(np.nan)
                        else:
                            if take == 'mean':
                                maxvals.append(np.mean(nozero))
                            else:
                                maxvals.append(np.max(nozero))
                    
                    ltc = maxvals
                    all_rvals.append(ltc)
                  
                randvals = []
                for randi in range(100):
                    
                    random_model = f'{model}_random_{randi}'
                    
                    rfname = f'{RES_PATH}/{subject}/{subject}-{band}-{random_model}-R2-R2.npy'
                    
                    try:
                        R_model = np.load(rfname)
                    except FileNotFoundError:
                        print(f'{subject}: {random_model} in {band} band does not exist')
                        continue
            
                    rvals = R_model.copy()
                               
                    # turn the values into an evoked
                    evokedvals = mne.EvokedArray(data=np.expand_dims(rvals,1),
                                                 tmin=0.0,
                                                 info=surface_info)
                    
                    # now we turn it into a stc
                    stc = mne.stc_near_sensors(evokedvals,
                                               trans,
                                               subject,
                                               subjects_dir=subjects_dir,
                                               src=src,
                                               verbose=False
                                               )
                    
                    # morph to fsaverage
                    morph = mne.compute_source_morph(src=src,
                                                     subject_from=subject,
                                                     subject_to='fsaverage',
                                                     src_to=src_to,
                                                     subjects_dir=subjects_dir,
                                                     verbose=False)
                    
                    stc = morph.apply(stc)
                                   
                    # extract label R-values (raw if mode == None)
                    ltc = mne.extract_label_time_course(stc, lbl, src=src_to,
                                                        mode=mode,
                                                        allow_empty=True,
                                                        verbose=False)
                    
                    if mode == None:
                        # remove all zero-values (this means there was no sensor close
                        # to these vertices) and turn them into np.nan
                        maxvals = []
                        for lt in ltc:
                           
                            nozero = lt.copy()[lt != 0]
                            if len(nozero) == 0:
                                maxvals.append(np.nan)
                            else:
                                if take == 'mean':
                                    maxvals.append(np.mean(nozero))
                                else:
                                    maxvals.append(np.max(nozero))
                        
                        ltc = maxvals
                        
                    randvals.append(ltc)
                
                all_randvals.append(randvals)
                            
            # at this point, we have
            # a list with the R-values for the subjects in that parcel
            # a list of lists with the R-values for all per-subject random models
            # we can immediately make the statistic
            t_stats = []
            
            for randx in range(100):
                
                # get the random values
                randvals_test = [rv[randx] for rv in all_randvals]
                
                # do a related samples t-test
                t = ttest_rel(all_rvals, randvals_test)
                t_stats.append([randx, t.statistic[0], t.pvalue[0], t.df[0]])
                
            df_tvals = pd.DataFrame(data=np.array(t_stats), columns=['random_idx', 'statistic', 'pvalue', 'df'])
                        
            # store the t-values
            df_tvals.to_csv(f'{RES_PATH}/{band}_{parcel}_{model}_tvals.csv')
            

# %% loop over parcels
 # now that we have all the t-values, 
 # see how many are significant. If it's > 95 of them,
 # it's likely an actual effect
 # we provide the 


# %% exploration with some plots
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
from ieegTRFs.stats import two_sided

pvals = []

for model in FEATURES_SPLIT.keys():
    
    for label in labels:

        row = df_rvals.loc[(df_rvals['label'] == label.name)&
                           (df_rvals['model'] == model)]
    
        # don't do anything with the empty rows
        if len(row) == 0:
            continue
        
        # remove the subjects for which the value is NaN
        nansubs = []
    
        if pd.isna(row['rvalue'].values):
            continue
        
        # if not empty, get the corresponding values from the df_ranrvals
        ranrow = df_ranrvals.loc[(df_ranrvals['label'] == label.name)]
        ranrow = ranrow[ranrow['model'].str.startswith(model)]      
        
        dt = row['rvalue'].values
        
        # simple t-test to check differences
        for mdl in ranrow['model'].unique():
            rdt = ranrow.loc[ranrow['model'] == mdl, 'rvalue'].values
            
            t = ttest_rel(dt, rdt)
            
            print(t)
            
        
        #%%
        # extract p-values
        pval = two_sided(ranrow['rvalue'].values, row['rvalue'].values, 100)
        pvals.append(pval)
        
        if pval < 0.05:
        
            fig,ax=plt.subplots()
            ax.hist(ranrow['rvalue'].values)
            ax.axvline(row['rvalue'].values, color='r')
            ax.set_title(f'{subject}, {model}, {label.name}, p = {pval}')


