# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 14:15:04 2025

@author: slaats
"""
import os
import numpy as np
import pandas as pd
import pickle
import scipy
import mne
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import _rgb

from scipy.stats import percentileofscore

# %% 
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 

electrode_positions = {subject: pd.read_csv(f'{DATA_PATH}/derivatives/preprocessed/{subject}-fsav-electrode-verts-morph.csv') for subject in SUBJECTS}


# %%
for band in ['delta', 'nelson-gamma', 'theta']:
    
    band_results = []
    
    # load the rvalue from main effects
    # we use this to see which sensors are appropriate
    main_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')
    
    for subject in SUBJECTS:
        ch_names = surface_infos[subject].ch_names
        
        main_sub = main_rvals.loc[main_rvals['subject'] == subject]
        
        # pre-load the npy arrays
        split_rvals = {model: load_rvals(subject, band, model, is_random=False) for model in list(SPLIT_MAP.keys())}
        split_random = {model: load_rvals(subject, band, model, is_random=True) for model in list(SPLIT_MAP.keys())}
        
        for ch_name in main_sub['ch_name'].unique():
            
            main_ch = main_sub.loc[main_sub['ch_name'] == ch_name]
            
            # find index of this channel
            ch_idx = ch_names.index(ch_name)
            
            # see which features do * not negatively * contribute
            models_to_analyze = []
            
            # in a later step, we filter out the ones that were negative but not significant
            fts = main_ch.loc[~((main_ch['tvalue'] < 0) & (main_ch['pvalue'] <= 0.05)), 'feature'].values
            
            # extract the models
            for model, mfts in SPLIT_MAP.items():
                if len(mfts) == len(fts) and sorted(mfts) == sorted(fts):
                    
                    # we found a model to analyze!
                    sys = split_rvals[model][ch_idx]
                    ran_dist = np.array([split_random[model][i][ch_idx] for i in range(len(split_random[model]))])
                    
                    # p-value - one-way, only when better!
    
                    pvalue = (np.sum(ran_dist > sys) + 1) / (len(ran_dist) + 1)
                    percentile = percentileofscore(ran_dist, sys)
                
                    band_results.append({'band': band,
                                         'subject': subject,
                                         'ch_name': ch_name,
                                         'model': model,
                                         'percentile': percentile,
                                         'pvalue': pvalue,
                                         'sys_mean': sys,
                                         'random_mean': np.mean(ran_dist),
                                         'random_sd': np.std(ran_dist)})
                    
    
    band_df = pd.DataFrame(band_results)
    band_df.to_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
             