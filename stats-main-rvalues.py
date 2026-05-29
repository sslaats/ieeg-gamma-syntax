# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 14:30:37 2025

@author: slaats
"""
# %% 
import numpy as np
import pandas as pd
import pickle

from ieegTRFs.config import *
from ieegTRFs.ieeg import load_rvals
from ieegTRFs.stats import ols_permutation_test

pd.options.mode.chained_assignment = None

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
band = 'nelson-gamma'

#%% Load all r-values at the channel level
# feature matrix
feat_dict = dict.fromkeys(FEATURES)

for model,features in FEATURES.items():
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

rvalscollect = []

for subject in SUBJECTS:
    
    # get the number of channels
    fname = f'{DATA_PATH}/derivatives/preprocessed/{subject}-nelson-gamma-epochs.pkl'
    
    try:
        with open(fname, 'rb') as f:
            epochs = pickle.load(f)
    except FileNotFoundError:
        print(f'{subject}: epochs gamma band does not exist')
        continue
                
    info = epochs.info
    del epochs
    
    nchan = len(info.ch_names)
    
    # dataframe to aggregate the values
    all_rvals = np.zeros((nchan, len(FEATURES.keys()), 8), dtype='object')
    
    # loop over the models to get all the reconstruction accuracy values
    for i,(model,features) in enumerate(FEATURES.items()):
        
        rvals = load_rvals(subject, band, model)
        
        all_rvals[:,i,3] = rvals
        all_rvals[:,i,2] = info.ch_names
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

df_rvals.to_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')    
del rvalscollect, tmp, tmpreshape
    
# %% fitting an OLS model on each channel per subject...
skipped_sensors = []

df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']] = df_rvals[['surprisal', 'entropy', 'bottomup', 'topdown']].astype('category')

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
            
            for ft in ['surprisal[T.1.0]', 'entropy[T.1.0]', 'bottomup[T.1.0]', 'topdown[T.1.0]']:
        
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
channel_df.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')    
    
# %%
skipped_df = pd.DataFrame(skipped_sensors, columns=['band', 'subject', 'ch_name'])
skipped_df.to_csv(f'{RES_PATH}/{band}-rvals-negative-electrodes.csv')


