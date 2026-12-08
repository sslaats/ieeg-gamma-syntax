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
from ieegTRFs.stats import channel_ols_for_max_stat, one_sided

from joblib import Parallel, delayed
import tqdm

pd.options.mode.chained_assignment = None

# Part 1: Reconstruction accuracy values
feats = ['surprisal', 'entropy', 'bottomup', 'topdown']
band = 'nelson-gamma'

# Load all r-values at the channel level
df_rvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-electrodes-R2.csv')
df_rvals[feats] = df_rvals[feats].astype('category')

channel_df = []
pred_vals = df_rvals[0:16][feats].values

# permute matrix for one subject/channel 1000 times
np.random.seed(seed=33)
perm_matrices = [np.array([np.random.permutation(pred_vals[:,i]) for i in range(0,4)]).T for x in range(0,1000)]
with open(f'{RES_PATH}/{band}-permuted-predictors-for-max-statistic.pkl', 'wb') as f:
    pickle.dump(perm_matrices, f)

# %% sensors to analyze (only those with a max R2 that is positive)
channels_to_analyze = []
for subject in SUBJECTS:
    subdf = df_rvals.loc[df_rvals['subject'] == subject]
    
    for electrode in subdf['ch_name'].unique():
        
        elecdf = subdf.loc[subdf['ch_name'] == electrode]
        
        # best model
        sortedf = elecdf.sort_values(by='rvalue', ascending=False)
        best_model = sortedf.iloc[0,2]
        
        # we skip the sensors that had a 'best' rvalue which was negative
        if sortedf.iloc[0,4] >= 0:
            channels_to_analyze.append((subject, electrode))
            
# %% apply the permuted matrix to all channels in the 'keep' section
max_stats = np.zeros((1000,4))

# for each iteration,
for it in range(1000):
    
    # fit the same permuted variant across electrodes
    df_perm = df_rvals.copy()
    
    # add the permuted matrix to the dataframe
    df_perm[feats] = np.concatenate([perm_matrices[it]] * 1377)
    df_perm[feats] = df_perm[feats].astype('category')
    
    # perform test
    iteration = Parallel(n_jobs=12, prefer='threads')(delayed(channel_ols_for_max_stat)(
                             df_perm.copy(), subject, ch_name)
                             for subject,ch_name in tqdm.tqdm(channels_to_analyze))

    for ft_ix, ft in enumerate(feats):
        # get maximum stat
        max_stats[it,ft_ix] = np.max([np.abs(ch[f'{ft}[T.1.0]']) for ch in iteration])
        
# save the maximum statistics
max_df = pd.DataFrame(max_stats, columns = feats)
max_df.to_csv(f'{RES_PATH}/{band}-rvals-max-tvalues.csv')   

# %% load the original OLS coefficients - calculated in stats-main-rvalues.py
sys_tvals = pd.read_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2.csv')

# evaluate significance for every electrode and feature
# based on max stats distribution
stats_p = np.zeros(len(sys_tvals))

for ix, row in sys_tvals.iterrows():
    
    ft = row['feature']
    t = row['tvalue']
    
    # calculate p-values
    # we take the absolute value of the t-value for comparison
    # the max stats are also absolute values
    stats_p[ix] = one_sided(max_df[ft].values, np.abs(t), len(max_df))
    
sys_tvals['pvalue_max'] = stats_p
sys_tvals.to_csv(f'{RES_PATH}/{band}-rvals-pcoef-electrodes-R2-MAX.csv')   
