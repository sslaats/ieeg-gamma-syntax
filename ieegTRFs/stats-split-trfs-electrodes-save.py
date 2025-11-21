# -*- coding: utf-8 -*-
"""
Created on Thu Nov 20 13:33:12 2025

@author: slaats
"""

import os
import numpy as np
import pandas as pd
import pickle
import scipy
from scipy.signal import correlate, correlation_lags, find_peaks

from joblib import Parallel, delayed

import mne
from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals, load_trf
from ieegTRFs.utils import lag_span

import matplotlib.pyplot as plt
from scipy.stats import percentileofscore

# %% loop over 
for band in ['delta', 'nelson-gamma', 'theta']:
  
    df_band = pd.read_csv(f'{RES_PATH}/{band}-rvals-split-electrodes-R2.csv')
        
    # add split type column
    # create a column with the split type
    df_band['split_type'] = np.zeros((len(df_band)))
    for model in df_band['model'].unique():
        # get the split features present in the model
        split_type = FEATURES_SPLIT[model][-1:][0].split('_')
        split_type = '-'.join([split_type[0],split_type[-1]])
        
        df_band.loc[df_band['model']==model, 'split_type'] = [split_type]*len(df_band.loc[df_band['model']==model])
    
    results = {tp: [] for tp in df_band['split_type'].unique()} 
    
    signi = df_band.loc[df_band['pvalue'] <= 0.05]
    
    for subject in signi['subject'].unique():
        
        subj = signi.loc[signi['subject'] == subject]
        
        for model in subj['model'].unique():
            
            mdl = subj.loc[subj['model'] == model]
            
            # load TRF & random
            trf = load_trf(subject, band, model)
            rand = load_trf(subject, band, model, is_random=True)
            
            for ix,ch_row in mdl.iterrows():
                
                tmp = {}
                
                tmp['ch_name'] = ch_row['ch_name']
                tmp['subject'] = subject
                tmp['model'] = model
                
                splitter =  ch_row['split_type'].split('-')[1]
                splitted = ch_row['split_type'].split('-')[0]
                  
                # get index of channel
                ch_ix = trf.info['ch_names'].index(ch_row['ch_name'])
                
                ##### differences per time-point #####
                # high feature, low feature
                high = trf.coef_[:,-2,ch_ix]
                low = trf.coef_[:,-1,ch_ix]
                
                tmp[f'{splitted}-high-{splitter}'] = high
                tmp[f'{splitted}-low-{splitter}'] = low
                
                # random equivalents
                rand_high = [r[:,-2,ch_ix] for r in rand]
                rand_low = [r[:,-1,ch_ix] for r in rand]
                
                # we do some t-tests to see *when* these features are different
                # we take the difference and see when they are in the
                # upper or lower 2.5% of the distribution
                diff = high-low
                rand_diff = np.array([h-l for h,l in zip(rand_high, rand_low)])
                rand_diff = rand_diff.T
                
                # get the 95% confidence interval
                upper = np.array([np.percentile(rand_diff[i,:], 97.5) for i in range(rand_diff.shape[0])])
                lower = np.array([np.percentile(rand_diff[i,:], 2.5) for i in range(rand_diff.shape[0])])
                
                tmp['difference'] = diff
                tmp['difference_random_upper'] = upper
                tmp['difference_random_lower'] = lower
                
                # significance bar: if t >= np.percentile(t_rand, 95)
                sign_mask = np.array([True if (diff[i] >= np.percentile(rand_diff[i,:], 97.5)) or (diff[i] <= np.percentile(rand_diff[i,:], 2.5))  else np.nan for i,_ in enumerate(trf.times)],dtype=float)
                               
                ##### latency changes #####
                # cross-correlation
                lags_xcorr = correlation_lags(len(high), len(low), mode='same')
                corr = correlate(high, low, mode='same')
                #corr /= np.max(np.abs(corr))
                tmp['xcorr'] = corr
                                
                rand_corr = Parallel(n_jobs=-1, prefer='threads')(delayed(correlate)(
                    hi,lo, mode='same') for hi,lo in zip(rand_high, rand_low))
                
               # rand_corr = [r/np.max(np.abs(r)) for r in rand_corr]
                rand_corr = np.array(rand_corr)
                  
                # then, the crosscorrelation
                upper = np.array([np.percentile(rand_corr[:,i], 97.5) for i in range(len(lags_xcorr))])
                lower = np.array([np.percentile(rand_corr[:,i], 2.5) for i in range(len(lags_xcorr))])

                tmp['xcorr_random_upper'] = upper
                tmp['xcorr_random_lower'] = lower
                
                results[ch_row['split_type']].append(tmp)
                
    with open(f'{RES_PATH}/{band}-trfs-split-random-results.pkl', 'wb') as f:
        pickle.dump(results, f)
