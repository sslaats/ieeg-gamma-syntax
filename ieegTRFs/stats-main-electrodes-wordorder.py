# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 14:30:37 2025

@author: slaats
"""
# %% 
import os
import numpy as np
import pandas as pd
import pickle
import scipy

from ieegTRFs.config import *
from ieegTRFs.stats import lmer_permutation_test
from ieegTRFs.ieeg import load_rvals
import mne
import statsmodels.formula.api as smf

from joblib import Parallel, delayed
import tqdm

pd.options.mode.chained_assignment = None
#SUBJECTS = np.delete(SUBJECTS, np.where(SUBJECTS == 'sub-09'))

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']


# %% Get HCP MMP parcellation
#mne.datasets.fetch_hcp_mmp_parcellation(subjects_dir=subjects_dir, verbose=True)

# %% load the surface info and trans & create src if necessary
surface_infos = {subject: mne.io.read_info(f'{DATA_PATH}/derivatives/preprocessed/{subject}-surface-info.fif') for subject in SUBJECTS} 

#%% Load all r-values at the channel level
# feature matrix
feat_dict = dict.fromkeys(FEATURES_WO)

for model,features in FEATURES_WO.items():
    feat_vector = np.zeros((len(feats)))
    if 'surprisal' in features:
        feat_vector[0] = 1
    if 'entropy' in features:
        feat_vector[1] = 1
    if 'bottomup' in features:
        feat_vector[2] = 1
    if 'topdown' in features:
        feat_vector[3] = 1

    feat_dict[model] = feat_vector

for band in ['nelson-gamma']:
    rvalscollect = []

    for subject in SUBJECTS:
        
        nchan = len(surface_infos[subject].ch_names)
        
        # dataframe to aggregate the values
        all_rvals = np.zeros((nchan, len(FEATURES.keys()), 8), dtype='object')
        
        # loop over the models to get all the reconstruction accuracy values
        for i,(model,features) in enumerate(FEATURES_WO.items()):
            
            rvals = load_rvals(subject, band, model)
            
            all_rvals[:,i,3] = rvals
            all_rvals[:,i,2] = surface_infos[subject].ch_names
            all_rvals[:,i,1] = [model]*nchan
            all_rvals[:,i,0] = [subject]*nchan
            all_rvals[:,i,4:] = [feat_dict[model]]*nchan
                
        rvalscollect.append(all_rvals) 
        
    tmp = np.vstack(rvalscollect)
    tmpreshape = tmp.reshape((tmp.shape[0]*tmp.shape[1]), tmp.shape[2])
    df_rvals = pd.DataFrame(data=tmpreshape,
                            columns=['subject', 'model', 'ch_name', 'rvalue', 'surprisal', 'entropy', 'bottomup', 'topdown'])
    
    # set the features as categorical
    df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']] = df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].astype('category')
    df_rvals['rvalue'] = df_rvals['rvalue'].astype('float')
    df_rvals['nof'] = np.sum(df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].values, axis=1) + 3 # total number of features in the model
    
    df_rvals.to_csv(f'{RES_PATH}/{band}-rvals-electrodes-wordorder-R2.csv')    
    del rvalscollect, tmp, tmpreshape
    
# %% fitting a LMM on each channel per subject...
from ieegTRFs.stats import ols_permutation_test

skipped_sensors = []

for band in ['nelson-gamma']:
    
    df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-wordorder-R2.csv')
    
    channel_df = []
    
    for subject in SUBJECTS:
        subdf = df_rvals.loc[df_rvals['subject'] == subject]
        
        for electrode in subdf['ch_name'].unique():
            
            elecdf = subdf.loc[subdf['ch_name'] == electrode]
            
            # best model
            sortedf = elecdf.sort_values(by='rvalue', ascending=False)
            best_model = sortedf.iloc[0,2]
            
            # we skip the sensors that had a 'best' rvalue which was negative
            if sortedf.iloc[0,4] >= 0:
            
                # now a lmm
                #res = smf.ols(formula='rvalue ~ surprisal + entropy + bottomup + topdown', data=elecdf).fit()
                coef, t_obs, pvals, t_null = ols_permutation_test(elecdf)
                
                for ft in feats:
            
                    channel_df.append({'subject': subject,
                                       'band': band,
                                       'ch_name': electrode,
                                       'best_model': best_model,
                                       'feature': ft,
                                       'coef': coef[ft],
                                       'tvalue': t_obs[ft],
                                       'pvalue': pvals[ft]})
            
            else:
                skipped_sensors.append([band, subject, electrode])
                                   
    channel_df = pd.DataFrame(channel_df)
    channel_df.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-wordorder-R2.csv')    
    
# %% now do the same, but with both sets of results together
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-wordorder-R2.csv')
df_rvals['wordorder'] = np.ones(len(df_rvals))

prev = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
prev['wordorder'] = np.zeros(len(prev))

df_rvals = pd.concat([df_rvals,prev])
df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown', 'wordorder']] = df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown', 'wordorder']].astype('category')

# %%
channel_df = []

for subject in SUBJECTS:
    subdf = df_rvals.loc[df_rvals['subject'] == subject]
    
    for electrode in subdf['ch_name'].unique():
        
        elecdf = subdf.loc[subdf['ch_name'] == electrode]
        
        # best model
        sortedf = elecdf.sort_values(by='rvalue', ascending=False)
        best_model = sortedf.iloc[0,2]
        
        # we skip the sensors that had a 'best' rvalue which was negative
        if sortedf.iloc[0,4] >= 0:
        
            # now a lmm
            #res = smf.ols(formula='rvalue ~ surprisal + entropy + bottomup + topdown', data=elecdf).fit()
            coef, t_obs, pvals, t_null = ols_permutation_test(elecdf,
                                                              fmla='rvalue ~ surprisal + entropy + bottomup + topdown + wordorder',
                                                              features=['surprisal', 'entropy', 'bottomup', 'topdown', 'wordorder'])
            
            for ft in ['surprisal[T.1.0]', 'entropy[T.1.0]', 'bottomup[T.1.0]', 'topdown[T.1.0]', 'wordorder[T.1.0]']:
        
                channel_df.append({'subject': subject,
                                   'band': band,
                                   'ch_name': electrode,
                                   'best_model': best_model,
                                   'feature': ft[:-7],
                                   'coef': coef[ft],
                                   'tvalue': t_obs[ft],
                                   'pvalue': pvals[ft]})
        
        else:
            skipped_sensors.append([band, subject, electrode])
                               
channel_df = pd.DataFrame(channel_df)
channel_df.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-wordorder-comparison.csv')    